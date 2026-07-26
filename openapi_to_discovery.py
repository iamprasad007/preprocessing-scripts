#!/usr/bin/env python3
"""
openapi_to_discovery.py
-----------------------
Split an OpenAPI / Swagger spec (JSON or YAML) into one JSON document per
endpoint (path + method), ready to upload to IBM Watson Discovery.

Each output document contains:
  - title        : human title, e.g. "POST /pets - Create a pet"
  - content      : clean, natural-language rendering of the operation
                   (this is what you point Discovery's body/passage field at)
  - doc_type     : "openapi"
  - product      : from spec info.title, or --product override
  - version      : from spec info.version, or --version override
  - source_url   : --source-base + path (so Assistant citations link somewhere)
  - method, path, operation_id, tags, deprecated : structured metadata/filters
  - parameters, request_body, responses : structured detail (kept for exact lookups)

Usage:
  python3 openapi_to_discovery.py SPEC [-o OUTDIR] [--product NAME]
                                  [--version VER] [--source-base URL]
                                  [--combined]

  SPEC            path to the OpenAPI/Swagger file (.json / .yaml / .yml)
  -o, --outdir    output directory (default: ./discovery_docs)
  --product       override the product name (default: spec info.title)
  --version       override the version   (default: spec info.version)
  --source-base   base URL for citations, e.g. https://docs.acme.com/api
                  final url = source-base + path  (e.g. .../api/pets)
  --combined      also write an NDJSON file (all docs, one per line) for bulk tools

Examples:
  python3 openapi_to_discovery.py petstore.yaml \\
      --product "Billing API" --version 3.2 \\
      --source-base https://docs.acme.com/billing
"""

import argparse
import json
import os
import re
import sys

try:
    import yaml  # PyYAML
except ImportError:  # pragma: no cover
    yaml = None

HTTP_METHODS = {"get", "put", "post", "delete", "patch", "options", "head", "trace"}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_spec(path):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    # Try JSON first (fast, strict); fall back to YAML (a superset of JSON).
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        if yaml is None:
            sys.exit("File isn't valid JSON and PyYAML isn't installed "
                     "(pip install pyyaml).")
        try:
            return yaml.safe_load(text)
        except yaml.YAMLError as e:
            sys.exit(f"Could not parse spec as JSON or YAML: {e}")


# ---------------------------------------------------------------------------
# $ref resolution (local refs only: #/components/... ), with cycle protection
# ---------------------------------------------------------------------------
def resolve_refs(node, root, seen=None):
    if seen is None:
        seen = set()
    if isinstance(node, dict):
        if "$ref" in node and isinstance(node["$ref"], str):
            ref = node["$ref"]
            if ref.startswith("#/"):
                if ref in seen:  # cycle -> stop expanding
                    return {"$ref": ref}
                target = _lookup_pointer(root, ref)
                if target is not None:
                    resolved = resolve_refs(target, root, seen | {ref})
                    # merge any sibling keys alongside the $ref (allowed in 3.1)
                    extra = {k: v for k, v in node.items() if k != "$ref"}
                    if isinstance(resolved, dict) and extra:
                        merged = dict(resolved)
                        merged.update(resolve_refs(extra, root, seen))
                        return merged
                    return resolved
            return node  # external ref: leave as-is
        return {k: resolve_refs(v, root, seen) for k, v in node.items()}
    if isinstance(node, list):
        return [resolve_refs(item, root, seen) for item in node]
    return node


def _lookup_pointer(root, ref):
    parts = ref.lstrip("#/").split("/")
    cur = root
    for p in parts:
        p = p.replace("~1", "/").replace("~0", "~")  # JSON-pointer unescape
        if isinstance(cur, dict) and p in cur:
            cur = cur[p]
        else:
            return None
    return cur


# ---------------------------------------------------------------------------
# Schema -> short readable string
# ---------------------------------------------------------------------------
def schema_summary(schema, depth=0):
    if not isinstance(schema, dict):
        return "any"
    if "$ref" in schema:
        return schema["$ref"].split("/")[-1]
    t = schema.get("type")
    if "enum" in schema:
        vals = ", ".join(map(str, schema["enum"][:8]))
        return f"enum[{vals}]"
    if t == "array":
        return f"array<{schema_summary(schema.get('items', {}), depth + 1)}>"
    if t == "object" or "properties" in schema:
        if depth >= 2:
            return "object"
        props = schema.get("properties", {})
        required = set(schema.get("required", []))
        if not props:
            return "object"
        parts = []
        for name, sub in list(props.items())[:20]:
            flag = "*" if name in required else ""
            parts.append(f"{name}{flag}: {schema_summary(sub, depth + 1)}")
        return "{ " + ", ".join(parts) + " }"
    fmt = schema.get("format")
    return f"{t}({fmt})" if fmt else (t or "any")


# ---------------------------------------------------------------------------
# Build the natural-language 'content' block
# ---------------------------------------------------------------------------
def render_content(method, path, op):
    lines = []
    summary = op.get("summary", "").strip()
    header = f"{method.upper()} {path}"
    if summary:
        header += f" - {summary}"
    lines.append(header)
    lines.append("")

    if summary:
        lines.append(f"Summary: {summary}")
    desc = (op.get("description") or "").strip()
    if desc:
        lines.append(f"Description: {desc}")
    if op.get("tags"):
        lines.append(f"Tags: {', '.join(op['tags'])}")
    if op.get("deprecated"):
        lines.append("DEPRECATED: this operation is deprecated.")
    lines.append("")

    params = op.get("parameters", []) or []
    if params:
        lines.append("Parameters:")
        for p in params:
            if not isinstance(p, dict):
                continue
            name = p.get("name", "?")
            loc = p.get("in", "?")
            req = "required" if p.get("required") else "optional"
            typ = schema_summary(p.get("schema", {}))
            pdesc = (p.get("description") or "").strip()
            line = f"  - {name} ({loc}, {typ}, {req})"
            if pdesc:
                line += f": {pdesc}"
            lines.append(line)
        lines.append("")

    rb = op.get("requestBody")
    if isinstance(rb, dict):
        req = "required" if rb.get("required") else "optional"
        content = rb.get("content", {})
        lines.append(f"Request body ({req}):")
        for media, mobj in content.items():
            schema = mobj.get("schema", {}) if isinstance(mobj, dict) else {}
            lines.append(f"  {media}: {schema_summary(schema)}")
        rbdesc = (rb.get("description") or "").strip()
        if rbdesc:
            lines.append(f"  {rbdesc}")
        lines.append("")

    responses = op.get("responses", {}) or {}
    if responses:
        lines.append("Responses:")
        for code, robj in responses.items():
            rdesc = ""
            if isinstance(robj, dict):
                rdesc = (robj.get("description") or "").strip()
            lines.append(f"  - {code}: {rdesc}".rstrip())
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def structured_params(op):
    out = []
    for p in op.get("parameters", []) or []:
        if not isinstance(p, dict):
            continue
        out.append({
            "name": p.get("name"),
            "in": p.get("in"),
            "required": bool(p.get("required")),
            "type": schema_summary(p.get("schema", {})),
            "description": (p.get("description") or "").strip(),
        })
    return out


def structured_responses(op):
    out = {}
    for code, robj in (op.get("responses", {}) or {}).items():
        if isinstance(robj, dict):
            out[str(code)] = (robj.get("description") or "").strip()
        else:
            out[str(code)] = ""
    return out


# ---------------------------------------------------------------------------
# Filenames
# ---------------------------------------------------------------------------
def slugify(method, path):
    slug = re.sub(r"[/{}]+", "_", path).strip("_")
    slug = re.sub(r"[^A-Za-z0-9_]+", "_", slug)
    slug = re.sub(r"_+", "_", slug).strip("_")
    return f"{method.lower()}_{slug or 'root'}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Split an OpenAPI spec into "
                                             "per-endpoint JSON docs for Watson Discovery.")
    ap.add_argument("spec")
    ap.add_argument("-o", "--outdir", default="discovery_docs")
    ap.add_argument("--product", default=None)
    ap.add_argument("--version", default=None)
    ap.add_argument("--source-base", default="")
    ap.add_argument("--combined", action="store_true",
                    help="also write all docs to a single NDJSON file")
    args = ap.parse_args()

    root = load_spec(args.spec)
    if not isinstance(root, dict) or "paths" not in root:
        sys.exit("This doesn't look like an OpenAPI spec (no top-level 'paths').")

    info = root.get("info", {}) if isinstance(root.get("info"), dict) else {}
    product = args.product or info.get("title") or "unknown"
    version = args.version or str(info.get("version") or "unknown")
    source_base = args.source_base.rstrip("/")

    os.makedirs(args.outdir, exist_ok=True)

    docs = []
    for path, path_item in (root.get("paths") or {}).items():
        if not isinstance(path_item, dict):
            continue
        # Parameters defined at the path level apply to every operation.
        shared_params = path_item.get("parameters", []) or []
        for method, op in path_item.items():
            if method.lower() not in HTTP_METHODS or not isinstance(op, dict):
                continue
            # merge shared + operation params, then resolve refs
            merged_op = dict(op)
            merged_op["parameters"] = shared_params + (op.get("parameters", []) or [])
            merged_op = resolve_refs(merged_op, root)

            summary = merged_op.get("summary", "").strip()
            title = f"{method.upper()} {path}"
            if summary:
                title += f" - {summary}"

            doc = {
                "title": title,
                "content": render_content(method, path, merged_op),
                "doc_type": "openapi",
                "product": product,
                "version": version,
                "source_url": (source_base + path) if source_base else "",
                "method": method.upper(),
                "path": path,
                "operation_id": merged_op.get("operationId", ""),
                "tags": merged_op.get("tags", []),
                "deprecated": bool(merged_op.get("deprecated", False)),
                "parameters": structured_params(merged_op),
                "responses": structured_responses(merged_op),
            }
            docs.append(doc)

            fname = slugify(method, path) + ".json"
            with open(os.path.join(args.outdir, fname), "w", encoding="utf-8") as f:
                json.dump(doc, f, ensure_ascii=False, indent=2)

    if not docs:
        sys.exit("No operations found under 'paths'. Nothing written.")

    if args.combined:
        combined_path = os.path.join(args.outdir, "_all_endpoints.ndjson")
        with open(combined_path, "w", encoding="utf-8") as f:
            for d in docs:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"Wrote {len(docs)} endpoint document(s) to {args.outdir}/")
    print(f"  product = {product!r}   version = {version!r}")
    if source_base:
        print(f"  source_url base = {source_base}")
    else:
        print("  (no --source-base given: source_url is empty; "
              "Assistant citations won't have a link)")


if __name__ == "__main__":
    main()
