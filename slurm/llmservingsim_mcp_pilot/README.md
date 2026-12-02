# Two-turn LLMServingSim campaign

These are the scripts that ran the campaign behind Table 6 of the paper, on the
Slurm cluster of Mila. They are the record of how that campaign ran, and they
cannot rerun it as committed: the launcher accepts the frozen evaluator source
only at one fixed path of that cluster, and only if it matches a manifest of
1,731 files that this repository does not contain. A new campaign therefore
needs a new evaluator commitment, a new campaign label, and the changes listed
under "Cluster assumptions". The commands below are read from the scripts; they
were not rerun for this release.

## Protocol

Each arm gets exactly two model calls in one resumed thread. Both arms finish
exactly eight public experiments and sixteen policy runs before the checkpoint
that ends turn one, and neither arm can run a public experiment in turn two.

## Steps

Every path is absolute. `PROJECT_ROOT` is a committed Git checkout of this
repository, and the API key is in `$HOME/.config/evidencetree/openai-api-key`
with mode 0600.

1. Build a setup root: the simulator checkout, the container image, and the
   pinned Python runtimes. The evaluator uses a second setup root, which the
   same commands build.

   ```bash
   PYTHONPATH="$PROJECT_ROOT" python3 -m benchmarks.llmservingsim_discovery.infra.budget \
     --ledger "$SETUP_RUN_ROOT/authorization-ledger.json" init
   AUTH=$(sbatch --parsable --export=NONE \
     "$PROJECT_ROOT/slurm/llmservingsim/02_authenticated_probe.sbatch" "$PROJECT_ROOT" "$SETUP_RUN_ROOT")
   sbatch --export=NONE --dependency "afterok:$AUTH" \
     "$PROJECT_ROOT/slurm/llmservingsim/03_setup.sbatch" "$PROJECT_ROOT" "$SETUP_RUN_ROOT"
   ```

   The result is `SETUP_ROOT="$SETUP_RUN_ROOT/setup"`, and
   `HOST_PYTHON="$SETUP_ROOT/host-agent-python/bin/python3.10"`.

2. Stage a read-only copy of the source on scratch storage. The precommit
   computes the manifest of this copy itself and rejects paths that commonly
   hold secrets.

   ```bash
   rsync -a --delete --exclude=.git --exclude=.venv --exclude=__pycache__ \
     --exclude=.env --exclude='.env.*' --exclude='*.pyc' \
     "$PROJECT_ROOT/" "$STAGED_SOURCE/"
   chmod -R a-w "$STAGED_SOURCE"
   ```

3. Create the precommit before any episode runs, in a new `RUN_ROOT`:

   ```bash
   env -u HOME PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
   PYTHONPATH="$STAGED_SOURCE:$STAGED_SOURCE/src" \
   "$HOST_PYTHON" -B -m \
   benchmarks.llmservingsim_mcp_pilot.prepare_two_turn_precommit prepare \
   --staged-source "$STAGED_SOURCE" --run-root "$RUN_ROOT" \
   --precommit "$RUN_ROOT/two-turn-fallback-precommit.json"
   ```

4. Launch the eight episodes. The script rechecks the source tree and the
   frozen evaluator tree, submits the array held, writes the launch receipt,
   and only then releases the array.

   ```bash
   bash "$STAGED_SOURCE/slurm/llmservingsim_mcp_pilot/submit_two_turn_fallback.sh" \
     "$STAGED_SOURCE" "$RUN_ROOT" "$SETUP_ROOT" \
     "$RUN_ROOT/two-turn-fallback-precommit.json" \
     "$FROZEN_EVALUATOR_SOURCE" "$EVALUATOR_SETUP_ROOT" 8
   ```

5. Launch the evaluation with the job ID of that array. The script submits a
   fresh evaluator array and the audit after the episodes, the reducer after
   the evaluator, and the scorer after both the reducer and the audits of all
   eight episodes.

   ```bash
   bash "$STAGED_SOURCE/slurm/llmservingsim_mcp_pilot/submit_two_turn_fallback_evaluation.sh" \
     "$STAGED_SOURCE" "$RUN_ROOT" "$FROZEN_EVALUATOR_SOURCE" \
     "$EVALUATOR_SETUP_ROOT" \
     "$STAGED_SOURCE/paper/data/llmservingsim/interleaved-global-evaluator-preregistration.json" \
     "$RUN_ROOT/two-turn-fallback-precommit.json" \
     "$RUN_ROOT/two-turn-fallback-launch-receipt.json" \
     "$ARRAY_JOB_ID" 64
   ```

The scorer runs only if
`two-turn-fallback-audit/two-turn-campaign-audit.json` lists eight successful
audits.

## Cluster assumptions

- `slurm/llmservingsim/common.sh` requires Singularity 3.7.1 at the CVMFS path
  of Mila, run roots under `/network/scratch/`, and a compute node: it refuses
  a host whose name contains `login`.
- Every sbatch file names the partition `main-cpu`.
- `03_setup.sbatch` needs outbound network access from the compute node, for
  GitHub and Docker Hub.
- The submit scripts hold and release their own jobs with `sbatch --hold` and
  `scontrol release`.
