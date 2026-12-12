#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Count-boundary checks for the raw F32 M256 projection schedule."""

from pathlib import Path
import sys

ROWS = 512
WIDTH = 256
COLUMNS = 128
OUTPUT_ELEMENTS = ROWS * COLUMNS
COUNTS = (0, 1, 255, 256, 257, 511, 512, -1, 513)


def emit() -> str:
    args = "%input: buffer, %scales: buffer, %weight: buffer, %count: buffer, %output: buffer"
    values = "%input, %scales, %weight, %count, %output"
    types = (
        f"tensor<{ROWS * WIDTH}xf16>,tensor<{ROWS * 2}xf32>,"
        f"tensor<{COLUMNS * WIDTH}xf32>,tensor<3xi32>,"
        f"tensor<{OUTPUT_ELEMENTS}xf32>"
    )
    out = [
        f"""kernel.decl @llm.platform.projection.f32_scaled_f16_store_m256(%rows: index, %input_width: index, %n: index) launch(%rows0: index, %width0: index, %columns0: index, %count: buffer, %input: buffer, %scales: buffer, %weight: buffer, %output: buffer)

func.def @raw_bulk.active(%count: buffer) -> (index) {{
  %off = index.constant 0 : offset
  %z = index.constant 0 : index
  %zero32 = scalar.constant 0 : i32
  %limit32 = scalar.constant {ROWS} : i32
  %view = buffer.view %count[%off] : buffer -> view<3xi32>
  %word = view.load %view[0] : view<3xi32> -> i32
  %nonnegative = scalar.cmpi sge, %word, %zero32 : i32
  %bounded = scalar.cmpi sle, %word, %limit32 : i32
  %valid = scalar.andi %nonnegative, %bounded : i1
  %safe = scf.select %valid, %word, %zero32 : i32
  %active = index.cast %safe : i32 to index
  func.return %active : index
}}

func.def @raw_bulk.init({args}) {{
  %off = index.constant 0 : offset
  %z = index.constant 0 : index
  %o = index.constant 1 : index
  %rows = index.constant {ROWS} : index
  %active = func.call @raw_bulk.active(%count) : (buffer) -> (index)
  %view = buffer.view %scales[%off] : buffer -> view<{ROWS}x2xf32>
  %zero = scalar.constant 0.0 : f32
  %one = scalar.constant 1.0 : f32
  scf.for %row = [%z to %rows step %o] {{
    %live = index.cmp ult, %row, %active : index
    %inverse = scf.select %live, %one, %zero : f32
    view.store %zero, %view[%row,0] : f32, view<{ROWS}x2xf32>
    view.store %inverse, %view[%row,1] : f32, view<{ROWS}x2xf32>
  }}
  func.return
}}

command.def @raw_bulk.subject() launch({args}) {{
  %rows = index.constant {ROWS} : index
  %width = index.constant {WIDTH} : index
  %columns = index.constant {COLUMNS} : index
  kernel.launch @llm.platform.projection.f32_scaled_f16_store_m256[%rows,%width,%columns](%rows,%width,%columns,%count,%input,%scales,%weight,%output) : [index,index,index](index,index,index,buffer,buffer,buffer,buffer,buffer)
  command.return
}}

func.def @raw_bulk.expected({args}) {{
  %off = index.constant 0 : offset
  %z = index.constant 0 : index
  %o = index.constant 1 : index
  %rows = index.constant {ROWS} : index
  %columns = index.constant {COLUMNS} : index
  %active = func.call @raw_bulk.active(%count) : (buffer) -> (index)
  %view = buffer.view %output[%off] : buffer -> view<{ROWS}x{COLUMNS}xf32>
  %zero = scalar.constant 0.0 : f32
  %product = scalar.constant {float(WIDTH)} : f32
  scf.for %row = [%z to %rows step %o] {{
    %live = index.cmp ult, %row, %active : index
    %value = scf.select %live, %product, %zero : f32
    scf.for %column = [%z to %columns step %o] {{
      view.store %value, %view[%row,%column] : f32, view<{ROWS}x{COLUMNS}xf32>
    }}
  }}
  func.return
}}
"""
    ]
    for count in COUNTS:
        name = str(count).replace("-", "neg")
        out.append(f"""check.scenario @raw_bulk_count_{name} {{
  check.trial[1](%trial: index, %entropy: check.entropy) {{
    %input = check.generate.fill value(1.0) : tensor<{ROWS * WIDTH}xf16>
    %scales = check.generate.fill value(-9.0) : tensor<{ROWS * 2}xf32>
    %weight = check.generate.fill value(1.0) : tensor<{COLUMNS * WIDTH}xf32>
    %count = check.generate.fill value({count}) : tensor<3xi32>
    %owner = check.generate.fill value(-991.0) : tensor<{OUTPUT_ELEMENTS + 8}xf32>
    %output = check.tensor.view %owner offset(16) : tensor<{OUTPUT_ELEMENTS + 8}xf32> -> tensor<{OUTPUT_ELEMENTS}xf32>
    %prefix_guard = check.tensor.view %owner offset(0) : tensor<{OUTPUT_ELEMENTS + 8}xf32> -> tensor<4xf32>
    %suffix_guard = check.tensor.view %owner offset({4 * (OUTPUT_ELEMENTS + 4)}) : tensor<{OUTPUT_ELEMENTS + 8}xf32> -> tensor<4xf32>
    check.generate<@raw_bulk.init>({values}) : ({types}) -> ()
    check.compare<@raw_bulk.subject, @raw_bulk.expected>({values}) : ({types}) -> () {{
      check.expect.bitwise actual(%output) expected(%output) : tensor<{OUTPUT_ELEMENTS}xf32>
      check.expect.bitwise actual(%prefix_guard) expected(%prefix_guard) : tensor<4xf32>
      check.expect.bitwise actual(%suffix_guard) expected(%suffix_guard) : tensor<4xf32>
      check.expect.bitwise actual(%input) expected(%input) : tensor<{ROWS * WIDTH}xf16>
      check.expect.bitwise actual(%scales) expected(%scales) : tensor<{ROWS * 2}xf32>
      check.expect.bitwise actual(%weight) expected(%weight) : tensor<{COLUMNS * WIDTH}xf32>
      check.expect.bitwise actual(%count) expected(%count) : tensor<3xi32>
    }}
  }}
  check.return
}}
""")
    return "".join(out)


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(emit())
