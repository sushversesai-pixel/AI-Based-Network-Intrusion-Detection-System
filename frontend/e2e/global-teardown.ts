import fs from "node:fs";
import path from "node:path";

/** Remove the isolated temporary data directory created for this E2E run. */
export default async function globalTeardown(): Promise<void> {
  const tmp = process.env.NIDS_E2E_TMP;
  if (!tmp) return;
  if (!path.basename(tmp).startsWith("nids-e2e-")) return;
  try {
    fs.rmSync(tmp, { recursive: true, force: true });
  } catch {
    // Files can be briefly locked on Windows after the server exits. The OS
    // temp cleaner will remove them; never fail the test run for cleanup.
  }
}
