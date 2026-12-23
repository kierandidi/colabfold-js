import { af3TmScores } from "../heads/tm-score.js";
import { ROSETTAFOLD3, OPENDDE } from "./dialect.js";

/** Keep labeled chain tables in output order. RF3 scores global interfaces between model units. */
export function familyTmScores(dialect, modelAsymId, input) {
  const rf3 = dialect === ROSETTAFOLD3;
  const globalAsymId = rf3 ? modelAsymId : input.asymId;
  const scores = af3TmScores(rf3 ? { ...input, globalAsymId, globalFrame: input.seqMask } : input);
  if (rf3 || dialect === OPENDDE || dialect?.protenixScores) {
    let first;
    for (let t = 0; t < input.tokens; t++) {
      if (!(input.seqMask[t] > 0)) continue;
      first ??= globalAsymId[t];
      if (globalAsymId[t] !== first) return scores;
    }
    if (first !== undefined) scores.iptm = 0;
  }
  return scores;
}
