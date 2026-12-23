import assert from "node:assert/strict";
import test from "node:test";
import { ESMFOLD2_COUNTS, actualSteps, esmfold2StepsFor } from "../fold/esmfold2/model.js";
import { SAMPLER_DEFAULTS, SAMPLER_PRESETS } from "../webgpu/esmfold2/fold.js";
import { SAMPLER_DEFAULTS as gl } from "../webgl/esmfold2/sampler.js";

for (const options of [{}, { atomised: true }, { residues: 2048 }, { residues: 2049 }, {residues:4080}]) {
  test(`ESMFold2 scheduled and effective steps ${JSON.stringify(options)}`, () => {
    for (const [asked, effective] of [[undefined,138],[15,11],[64,45],[200,138]]) {
      const scheduled = esmfold2StepsFor(asked, options);
      assert.equal(scheduled, asked ?? 200);
      assert.ok(ESMFOLD2_COUNTS.diffusion.values.includes(scheduled));
      assert.equal(SAMPLER_PRESETS[`diffusion-${scheduled}`].steps, scheduled);
      assert.equal(actualSteps(`diffusion-${scheduled}`), effective);
    }
    assert.deepEqual([ESMFOLD2_COUNTS.diffusion.preferred, SAMPLER_DEFAULTS.steps, gl.steps], [200,200,200]);
  });
}
