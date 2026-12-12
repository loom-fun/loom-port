# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Private C++ paths from the same declared Loom products used as runfiles."""

def _product_file(target):
    files = target[DefaultInfo].files.to_list()
    if len(files) != 1 or files[0].is_directory:
        fail("Loom resource must declare exactly one file: " + str(target.label))
    return files[0]

def _loom_resources_impl(ctx):
    if not ctx.attr.products:
        fail("Loom resources require declared products")
    entries = []
    identifiers = {}
    for target, identifier in ctx.attr.products.items():
        if not identifier or identifier[0] not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_":
            fail("Loom resource identifier must be a C++ identifier: " + identifier)
        for char in identifier.elems():
            if char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789":
                fail("Loom resource identifier must be a C++ identifier: " + identifier)
        if identifier == "kAllProducts":
            fail("reserved Loom resource identifier: " + identifier)
        if identifier in identifiers:
            fail("duplicate Loom resource identifier: " + identifier)
        identifiers[identifier] = True
        path = _product_file(target).short_path
        if path.startswith("/") or "\\" in path or ":" in path or any([part in ["", ".", ".."] for part in path.split("/")]):
            fail("Loom resource must have a main-repository relative path: " + path)
        entries.append((identifier, path))
    lines = [
        "// Generated from declared Loom resource outputs; do not edit.",
        "#ifndef LOOM_PORT_LOOM_PORT_LIBRARY_RESOURCES_H_",
        "#define LOOM_PORT_LOOM_PORT_LIBRARY_RESOURCES_H_",
        "namespace hrx::loom_port::resources {",
    ]
    for identifier, path in sorted(entries):
        escaped = path.replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")
        lines.append('inline constexpr const char %s[] = "%s";' % (identifier, escaped))
    lines.append("inline constexpr const char* kAllProducts[] = {")
    for identifier, _ in sorted(entries):
        lines.append("    " + identifier + ",")
    lines.extend([
        "};",
        "}  // namespace hrx::loom_port::resources",
        "#endif  // LOOM_PORT_LOOM_PORT_LIBRARY_RESOURCES_H_",
        "",
    ])
    ctx.actions.write(ctx.outputs.out, "\n".join(lines))
    return [DefaultInfo(files = depset([ctx.outputs.out]))]

loom_resources = rule(
    implementation = _loom_resources_impl,
    attrs = {
        "products": attr.label_keyed_string_dict(allow_files = True, mandatory = True),
        "out": attr.output(mandatory = True),
    },
)

def _loom_asset_bundle_impl(ctx):
    replacements = {}
    for target, identifier in ctx.attr.bytecode_products.items():
        if identifier in replacements:
            fail("Duplicate Loom bytecode replacement: " + identifier)
        replacements[identifier] = _product_file(target)
    if any([identifier not in ctx.attr.products.values() for identifier in replacements]):
        fail("Bytecode replacement must correspond to a declared export product")
    files = {}
    for target, identifier in ctx.attr.products.items():
        source = _product_file(target)
        payload = replacements.get(identifier, source)

        # Distinct C++ names may alias the same Bazel product. A logical path
        # can only choose one payload.
        if source.short_path in files and files[source.short_path] != payload:
            fail("Conflicting Loom payloads for path: " + source.short_path)
        files[source.short_path] = payload
    args = ctx.actions.args()
    args.add(ctx.outputs.out)
    for name in sorted(files):
        args.add(name)
        args.add(files[name])
    ctx.actions.run(
        executable = ctx.executable._packer,
        inputs = depset(files.values()),
        outputs = [ctx.outputs.out],
        arguments = [args],
        mnemonic = "LoomAssetBundle",
    )
    return [DefaultInfo(files = depset([ctx.outputs.out]))]

loom_asset_bundle = rule(
    implementation = _loom_asset_bundle_impl,
    attrs = {
        "products": attr.label_keyed_string_dict(allow_files = True, mandatory = True),
        "bytecode_products": attr.label_keyed_string_dict(),
        "out": attr.output(mandatory = True),
        "_packer": attr.label(default = "//build_tools:pack_loom_assets", executable = True, cfg = "exec"),
    },
)
