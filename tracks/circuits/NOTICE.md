# Circuit sources and their licence

The files in `source/` are the GeoJSON centrelines of 23 racing circuits, copied unchanged from
the repository `bacinger/f1-circuits` (https://github.com/bacinger/f1-circuits), commit
`fda4a2f74728fa033c81ba8d3b628966a4a095d2` (2026-11-23). `scripts/make_circuits.py` turns them
into the track files `circuit_<name>.json` beside this notice (limitation L5.1a, ADR-107).

The lines are community-traced GPS centrelines, not official surveys, and NeuroDrive is not
connected with any circuit, series or rights holder. The track files change the lines: they start
on each circuit's start line, are smoothed, and are moved by a few metres where a 12 m road could
not otherwise be driven (ADR-107 lists every change).

The source files are used under the MIT licence:

```
MIT License

Copyright (c) 2019-2025 Tomislav Bacinger

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
