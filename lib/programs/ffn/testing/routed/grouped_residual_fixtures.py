#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Exact grouped and indexed expert fold boundaries."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys


def load(path):
    spec = spec_from_file_location("routed_fixtures", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def emit_case(fixtures, count, width=2048, fanout=8, mode="residual"):
    capacity = 512
    groups = fanout
    minimum = 256
    suffix = "negative" if count < 0 else str(count)
    name = f"grouped_{mode}_d{width}_t{fanout}_a{suffix}"
    out = fixtures.Emit()
    args = ["count", "forward", "grouped", "indexed", "weights", "out", "seed"]

    out.func(name + ".init", args)
    out.view("count", 3, "i32")
    out.put("count", 0, count, 3, "i32")
    out.put("count", 1, 0, 3, "i32")
    out.put("count", 2, 0, 3, "i32")
    out.view("forward", capacity * fanout, "i32")
    out.view("grouped", groups * width)
    out.view("indexed", capacity * fanout * width)
    for slot, value in enumerate((16777216.0, 1.0, -16777216.0)):
        out.put("grouped", slot * width, value, groups * width)
    out.add(f"""  %zero_row = index.constant 0 : index
  %one_row = index.constant 1 : index
  %rows = index.constant {capacity} : index
  %slots = index.constant {fanout} : index
  %width = index.constant {width} : index
  %indexed_stride = index.constant {fanout * width} : index
  %cancel_large = scalar.constant 16777216.0 : f32
  %cancel_one = scalar.constant 1.0 : f32
  %cancel_negative = scalar.constant -16777216.0 : f32
  %indexed_tail = scalar.constant 2.0 : f32
  scf.for %row = [%zero_row to %rows step %one_row] {{
    %forward_base = index.mul %row, %slots : index
    %indexed_base = index.mul %row, %indexed_stride : index
    scf.for %slot = [%zero_row to %slots step %one_row] {{
      %forward_index = index.add %forward_base, %slot : index
      %mapped = index.cast %slot : index to i32
      view.store %mapped, %forward_view[%forward_index] : i32, view<{capacity * fanout}xi32>
    }}
    %indexed_1 = index.add %indexed_base, %width : index
    %two_width = index.add %width, %width : index
    %indexed_2 = index.add %indexed_base, %two_width : index
    %three_width = index.add %two_width, %width : index
    %indexed_3 = index.add %indexed_base, %three_width : index
    view.store %cancel_large, %indexed_view[%indexed_base] : f32, view<{capacity * fanout * width}xf32>
    view.store %cancel_one, %indexed_view[%indexed_1] : f32, view<{capacity * fanout * width}xf32>
    view.store %cancel_negative, %indexed_view[%indexed_2] : f32, view<{capacity * fanout * width}xf32>
    view.store %indexed_tail, %indexed_view[%indexed_3] : f32, view<{capacity * fanout * width}xf32>
  }}""")
    out.end()

    body = f"""  %C = index.constant {capacity} : index
  %G = index.constant {groups} : index
  %minimum = index.constant {minimum} : index
  %post_add = scalar.constant {str(mode == "residual").lower()} : i1
  %seeded = scalar.constant {str(mode == "seeded").lower()} : i1
  %width = index.constant {width} : index
  %top = index.constant {fanout} : index
"""
    if width == 2048 and fanout == 8 and mode != "seeded":
        body += "  kernel.launch @llm.routing.weighted_top8_grouped_2048[%C, %post_add](%C, %G, %minimum, %post_add, %count, %forward, %grouped, %indexed, %weights, %out, %seed) : [index, i1](index, index, index, i1, buffer, buffer, buffer, buffer, buffer, buffer, buffer)"
    else:
        kernel = (
            "weighted_topk_grouped_wide" if width == 2304 else "weighted_topk_grouped"
        )
        body += f"  kernel.launch @llm.routing.{kernel}[%C, %width, %top, %seeded, %post_add](%C, %width, %top, %G, %minimum, %seeded, %post_add, %count, %forward, %grouped, %indexed, %weights, %out, %seed) : [index, index, index, i1, i1](index, index, index, index, index, i1, i1, buffer, buffer, buffer, buffer, buffer, buffer, buffer)"
    out.command(name + ".actual", args, body)

    out.func(name + ".expected", args)
    out.view("out", capacity * width)
    active = count if 0 <= count <= capacity else 0
    seed_only = 0.0 if mode == "plain" else 1.0
    channel_zero = float(mode == "residual")
    if count < minimum:
        channel_zero += 2.0
    out.add(f"""  %zero = index.constant 0 : index
  %one = index.constant 1 : index
  %width = index.constant {width} : index
  %end = index.constant {capacity * width} : index
  %active = index.constant {active} : index
  %channel_zero = scalar.constant {channel_zero} : f32
  %seed_only = scalar.constant {seed_only} : f32
  %inactive = scalar.constant 0.0 : f32
  scf.for %i = [%zero to %end step %one] {{
    %row = index.div %i, %width : index
    %channel = index.rem %i, %width : index
    %first = index.cmp eq, %channel, %zero : index
    %active_result = scf.select %first, %channel_zero, %seed_only : f32
    %live = index.cmp ult, %row, %active : index
    %result = scf.select %live, %active_result, %inactive : f32
    view.store %result, %out_view[%i] : f32, view<{capacity * width}xf32>
  }}""")
    out.end()

    out.scenario(
        name,
        [
            ("count", 3, "i32", -99),
            ("forward", capacity * fanout, "i32", 0),
            ("grouped", groups * width, "f32", 0.0),
            ("indexed", capacity * fanout * width, "f32", 0.0),
            ("weights", capacity * fanout, "f32", 1.0),
            ("out", capacity * width, "f32", -9.0),
            (
                "seed",
                8 if active == 0 else capacity * width,
                "f32",
                "nan" if active == 0 else 1.0,
            ),
        ],
        ["out"],
    )
    return "\n".join(out.lines) + "\n"


def main():
    fixtures = load(sys.argv[1])
    declarations = """kernel.decl @llm.routing.weighted_topk_grouped(%rows: index, %width: index, %top: index, %seeded: i1, %post_add: i1) launch(%rows_arg: index, %width_arg: index, %top_arg: index, %grouped_rows: index, %minimum: index, %seeded: i1, %post_add: i1, %count: buffer, %forward: buffer, %products: buffer, %indexed: buffer, %weights: buffer, %out: buffer, %seed: buffer)
kernel.decl @llm.routing.weighted_topk_grouped_wide(%rows: index, %width: index, %top: index, %seeded: i1, %post_add: i1) launch(%rows_arg: index, %width_arg: index, %top_arg: index, %grouped_rows: index, %minimum: index, %seeded: i1, %post_add: i1, %count: buffer, %forward: buffer, %products: buffer, %indexed: buffer, %weights: buffer, %out: buffer, %seed: buffer)
kernel.decl @llm.routing.weighted_top8_grouped_2048(%rows: index, %post_add: i1) launch(%rows_arg: index, %grouped_rows: index, %minimum: index, %post_add: i1, %count: buffer, %forward: buffer, %products: buffer, %indexed: buffer, %weights: buffer, %out: buffer, %seed: buffer)
"""
    cases = (0, 255, 256, 512, -1, 513)
    Path(sys.argv[2]).write_text(
        declarations
        + "".join(emit_case(fixtures, count) for count in cases)
        + "".join(
            emit_case(fixtures, count, 2048, 6, "seeded") for count in (255, 256, 0)
        )
        + "".join(emit_case(fixtures, count, 2304, 8, "plain") for count in (255, 256))
    )


if __name__ == "__main__":
    main()
