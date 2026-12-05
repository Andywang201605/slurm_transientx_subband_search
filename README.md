# uwlsub – subband single-pulse search of Parkes UWL data

```
 *.sf (30 s each) ──scan──► SQLite: files ─► batches ─► tasks
 per FILE   : convert  = digifil -> full-band .fil -> cut into subbands (one pass)
 per BATCH  : search   = TransientX on the batch's consecutive subband filterbanks, per subband

 files_per_batch = 4, overlap_files = 1:
     batch 0: f0 f1 f2 f3             convert f0-f3, search, delete f0-f2
     batch 1:          f3 f4 f5 f6    convert f4-f6 (f3 is reused), search, delete f3-f5
     batch 2:                   f6 f7 f8   ... to the end of the observation
```

A pulse straddling a file boundary is always inside one multi-file search; one straddling a batch
edge is inside the next batch thanks to the shared file. Candidates from the shared file are found
twice (end of one batch, start of the next) – de-duplicate by time (`{t_overlap}` tells you how
many seconds are shared).

## Install
No install: put the `uwl_subband_search` directory somewhere on the shared filesystem.
Needs Python ≥ 3.9 + `numpy` on the login *and* compute nodes (`tomli` if Python < 3.11).
`digifil` and `TransientX` run only inside their Apptainer images.

## Workflow
```bash
cp config.example.toml myrun.toml   # edit paths, images, slurm, subbands, search args
export PYTHONPATH=/path/to/uwl_subband_search
alias uwlsub='python3 -m uwlsub -c myrun.toml'

uwlsub scan                     # index new files, build batches + tasks (safe to re-run)
uwlsub submit --dry-run         # inspect generated sbatch scripts
uwlsub submit --stage convert   # array job(s); search tasks only become eligible once convert is done
uwlsub submit --stage search
uwlsub status --failed
uwlsub watch --interval 300     # or: loop sync -> retry -> submit until all done
```
Other commands: `sync` (mark tasks failed when sacct says the job died, e.g. TIMEOUT/OOM),
`retry` (failed → pending, up to `[retry] max_attempts`), `reset --stage search --status done`
(force a re-run; `--batch TAG` limits it to one batch and its files), `plan` (create tasks after adding a subband or changing `[batching]`), `cleanup` (close finished batches), `run <task_id>` (run in the
foreground, no Slurm – good for testing one task).

## Batching, scheduling and DM setup
* **Batches** (`[batching]`): `files_per_batch` consecutive (time-adjacent) files are searched together,
  consecutive batches share `overlap_files`. Run `scan` after an observation is complete (or re-run
  later: new files extend the chain with a new batch that starts with the previous batch's last file).
* **Scheduling** (`[scheduling] max_active_batches`): a batch is *active* from the moment it is released
  (its files' convert jobs submitted) until all its searches are done. `submit` only releases new batches
  while fewer than the limit are active; searches are submitted as soon as all of a batch's files are
  converted. With `cleanup_converted = true` every converted file that no unfinished batch needs is
  deleted when a batch ends – done by the last search task itself, so disk is freed even without `watch`.
  `1` = strict sequence; `2` lets the next batch convert while the previous one is searched.
* **DM trials** (`[dm]`): `dms`/`ddm`/`ndm`, or `ddplan_file` (DDplan table; every row becomes one
  TransientX run per subband, outputs get `_s0`, `_s1` … suffixes). Override per N with `[dm.by_n]`
  or per explicit subband with `dm = {…}`; `ddplan_file` may contain `{n}`/`{subband}`. Values reach
  TransientX through `{dms} {ddm} {ndm} {downsamp}` in `[search].args`.
* If a deleted file is needed again (`reset --batch TAG`, or a batch appended later), it is simply
  converted again.

## Database (`<workdir>/search.sqlite`)
* `files` – path, source, UTC/MJD start, duration, nchan, tsamp, nbits, centre freq, bw, size …
* `batches` / `batch_files` – ordered file lists; `n_overlap`, `released_at`, `finished_at`, `outcome`
* `tasks` – `convert` per file, `search` per (batch, subband); status
  pending/submitted/running/done/failed/cleaned, attempts, slurm job id (`<array>_<idx>`), host,
  timestamps, message.
Useful: `uwlsub batches`, `uwlsub status [--by-subband] [--failed]`.

## Things you must check/adapt
1. **digifil arguments** (`[convert.digifil].args`): defaults give 8-bit output, all channels, for ONE input
   file. Add the time/frequency scrunching or scaling options you normally use.
2. **TransientX arguments** (`[search].args`): flags are placeholders – fill in thresholds, zapping etc.,
   and above all how your version takes several consecutive filterbanks (`"-f", "{inputs}"` passes them as
   separate arguments; `{listfile}` / `{inputs_csv}` are alternatives).
3. **Subbands** – two ways, usable together:
   * `[subband_splits] n = [52, 26, 13, 8, 4, 2, 1]`: for each N the band is split into N equal
     subbands (`nN_k0…`) and, for N > 1, into N-1 subbands shifted by half a subband
     (`nN_h0…`), so every edge of the normal set is the centre of a shifted subband.
     Channel ranges are computed from the real channel count of the converted filterbank, so
     they follow any `digifil -F` change; N need not divide the channel count (edges are rounded).
   * explicit `[[subbands]]` with `fmin`/`fmax` in MHz (every channel whose centre is inside).
   Your example list gives 52+51+26+25+13+12+8+7+4+3+2+1+1 = **205 subbands**, i.e. 205 search tasks per
   batch and roughly 13 × a full-band copy on disk per converted file (the N=1 file is a hard link).
   Keep `cleanup_converted = true`, set `array_limit` for the search stage with that in mind, and consider
   starting with a shorter list. Conversion cuts all subbands in a single pass over the data.
4. **Disk** – with `files_per_batch = 4` and 205 subbands, a batch holds ≈ 4 × 13 full-band-equivalents of
   data (the N=1 file is a hard link). Size `max_active_batches` accordingly; a full-band UWL 8-bit file is
   ~1.5 GB per 30 s.
5. **SQLite on network filesystems** – concurrent writers from many array tasks are serialised with
   `BEGIN IMMEDIATE` + retries and journal mode DELETE. This is usually fine on Lustre/GPFS with
   locking enabled but unreliable on some NFS setups; if you see "database is locked" storms,
   lower `array_limit` or tell me and I'll switch workers to write per-task status files that
   `sync` ingests.
6. Files are chained from header times (`adjacency_tol_sec`), so a gap in the observation never ends up
   inside one multi-file search.

## Tested
Scan → batches (4/1 overlap, partial last batch) → per-file convert → subband split → multi-file search → cleanup → reset/reconvert → failure → retry, against synthetic PSRFITS
headers and stand-in `digifil`/`transientx`/`sbatch`. Not tested against real UWL data,
real digifil/TransientX, or a real Slurm cluster.