# Source notices

## Code and model weights

Optimist builds on [Physical Intelligence's openpi](https://github.com/Physical-Intelligence/openpi).
The [Apache 2.0 license](../../LICENSE) covers the project code subject to the third-party notices below.
The source includes modified [MaxDiffusion](https://github.com/AI-Hypercomputer/maxdiffusion) and
[Qwix](https://github.com/google/qwix) trees with their respective
[MaxDiffusion](../../third_party/maxdiffusion/LICENSE) and [Qwix](../../third_party/qwix/LICENSE) licenses.
The inference wheel bundles MaxDiffusion code and its license. It omits Qwix and the scheduler test fixture.

The [YAM description](../../packages/optimist-core/src/optimist_core/yam.urdf) reproduces the
[I2RT Robotics MIT notice](https://github.com/i2rt-robotics/i2rt/blob/f68b07f9ccf47dbd33b0b2db17f9e8fa0ac5621e/LICENSE)
and records the adjustment to the lower limit of joint 4.

Model weights are supplied separately. For LTX-2.5 weights, see the
[LTX-2.x Community License Agreement](LICENSE-LTX-2.x.txt) and [acceptable use policy](LTX-AUP.pdf).
The inference wheel places those documents under `optimist/weight_terms/`, separate from
`optimist/LICENSE` and the [Gemma terms](../../LICENSE_GEMMA.txt) retained from openpi.
Relative links here refer to the source tree.

## Scheduler

The [scheduler fixture](../../src/optimist/video_prediction/_test_fixtures/fastwam_scheduler_continuous.py)
comes from [FastWAM](https://github.com/yuantianyuan01/FastWAM/blob/45d8e1458921d83f8ad6cf9ce993d371208dabd0/src/fastwam/models/wan22/schedulers/scheduler_continuous.py)
with a line wrapping change. The [JAX scheduler](../../src/optimist/video_prediction/joint/schedulers.py)
ports FastWAM's continuous flow matching implementation.

```text
MIT License

Copyright (c) 2026 The FastWAM Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

Except for third-party code and files that retain their original license
headers, this repository is released under the MIT License.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Client serialization

The [NumPy serialization adapter](../../packages/optimist-client/src/optimist_client/msgpack_numpy.py)
uses the implementation from [openpi](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/packages/openpi-client/src/openpi_client/msgpack_numpy.py).
It rejects object arrays.
The repository includes the [openpi license](../../LICENSE).

The adapter credits [msgpack-numpy](https://github.com/lebedov/msgpack-numpy). Its
[BSD license](https://github.com/lebedov/msgpack-numpy/blob/master/LICENSE.md) is reproduced below
and in the adapter distributed with the standalone client.

```text
Copyright (c) 2013-2022, Lev E. Givon.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

* Redistributions of source code must retain the above copyright
  notice, this list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above
  copyright notice, this list of conditions and the following
  disclaimer in the documentation and/or other materials provided
  with the distribution.
* Neither the name of Lev E. Givon nor the names of any
  contributors may be used to endorse or promote products derived
  from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## MaxDiffusion utilities

MaxDiffusion's LTX video implementation credits [Lightricks](https://github.com/Lightricks/LTX-Video).
Its [Flux utilities](../../third_party/maxdiffusion/src/maxdiffusion/models/flux/util.py)
credit [JFlux](https://github.com/ml-gde/jflux). Its
[test reporting utilities](../../third_party/maxdiffusion/src/maxdiffusion/utils/testing_utils.py)
adapt parts of pytest's [runner](https://github.com/pytest-dev/pytest/blob/897f151e/src/_pytest/runner.py#L66)
and [terminal reporter](https://github.com/pytest-dev/pytest/blob/897f151e/src/_pytest/terminal.py#L814).

```text
The MIT License (MIT)

Copyright (c) 2004 Holger Krekel and others

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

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
