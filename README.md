# uwlsub – subband single-pulse search of Parkes UWL data

```
 *.sf (30 s each)                         one "window" = files i and i+1 (sliding, stride 1)
      │  scan                                         │
      ▼                                               ▼
  SQLite: files ──► windows ──► tasks      convert task:  digifil f_i f_i+1 -> full-band .fil
                                                          -> cut into subbands (python)
                                           search tasks:  TransientX on each subband .fil (GPU)
```

Every file ends up in two windows (as 2nd file of the previous pair and 1st of the next),
so a pulse that straddles a file boundary is always fully inside one window.

## Install
No install: put the `uwl_subband_search` directory somewhere on the shared filesystem.
Needs Python ≥ 3.9 + `numpy` on the login *and* compute nodes (`tomli` if Python < 3.11).
`digifil` and `TransientX` run only inside their Apptainer images.

## Workflow
```bash
cp config.example.toml myrun.toml   # edit paths, images, slurm, subbands, search args
export PYTHONPATH=/path/to/uwl_subband_search
alias uwlsub='python3 -m uwlsub -c myrun.toml'

uwlsub scan                     # index new files, build windows + tasks (safe to re-run)
uwlsub submit --dry-run         # inspect generated sbatch scripts
uwlsub submit --stage convert   # array job(s); search tasks only become eligible once convert is done
uwlsub submit --stage search
uwlsub status --failed
uwlsub watch --interval 300     # or: loop sync -> retry -> submit until all done
```
Other commands: `sync` (mark tasks failed when sacct says the job died, e.g. TIMEOUT/OOM),
`retry` (failed → pending, up to `[retry] max_attempts`), `reset --stage search --status done`
(force a re-run), `plan` (create tasks after adding a subband), `run <task_id>` (run in the
foreground, no Slurm – good for testing one task).

## Database (`<workdir>/search.sqlite`)
* `files` – path, source, UTC/MJD start, duration, nchan, tsamp, nbits, centre freq, bw, size …
* `windows` – the file pairs (`tag` = UTC start of the first file; used in all output names)
* `tasks` – (window, stage, subband) with `status` pending/submitted/running/done/failed,
  attempts, slurm job id (`<array>_<idx>`), host, timestamps, message.

## Things you must check/adapt
1. **digifil arguments** (`[convert.digifil].args`). Defaults give 8-bit output, all channels, both
   files concatenated. Add time/frequency scrunching, polarisation or scaling options you normally use.
2. **TransientX arguments** (`[search].args`). The flags in the example are placeholders – fill in
   your DM range, thresholds, zapping etc. Placeholders available: `{input} {outdir} {prefix} {threads}
   {tag} {subband} {nchans} {fmin} {fmax}` (last three read from the subband file). Extras: `search_args` per explicit subband, or `[subband_splits.search_args]` per N.
3. **Subbands** – two ways, usable together:
   * `[subband_splits] n = [52, 26, 13, 8, 4, 2, 1]`: for each N the band is split into N equal
     subbands (`nN_k0…`) and, for N > 1, into N-1 subbands shifted by half a subband
     (`nN_h0…`), so every edge of the normal set is the centre of a shifted subband.
     Channel ranges are computed from the real channel count of the converted filterbank, so
     they follow any `digifil -F` change; N need not divide the channel count (edges are rounded).
   * explicit `[[subbands]]` with `fmin`/`fmax` in MHz (every channel whose centre is inside).
   Your example list gives 52+51+26+25+13+12+8+7+4+3+2+1+1 = **205 subbands per window**, i.e. 205
   search tasks and roughly 13 × a full-band copy on disk per window (the N=1 file is a hard link).
   Plan for `delete_input_after = true`, a generous `array_limit`, and consider starting with a
   shorter list. Conversion cuts all subbands in a single pass over the data.
4. **Disk** – full-band 8-bit UWL data are ~1.5 GB per 30 s file, so a window is ~3 GB before
   subbanding. `keep_fullband=false` deletes it after splitting; `delete_input_after=true` removes
   each subband file after a successful search (re-running a search then needs `reset --stage convert`).
5. **SQLite on network filesystems** – concurrent writers from many array tasks are serialised with
   `BEGIN IMMEDIATE` + retries and journal mode DELETE. This is usually fine on Lustre/GPFS with
   locking enabled but unreliable on some NFS setups; if you see "database is locked" storms,
   lower `array_limit` or tell me and I'll switch workers to write per-task status files that
   `sync` ingests.
6. Windows are built from header times (`adjacency_tol_sec`), so a gap in the observation never gets
   bridged by digifil.

## Tested
Scan → windows → convert → subband split → search → failure → retry, against synthetic PSRFITS
headers and stand-in `digifil`/`transientx`/`sbatch`. Not tested against real UWL data,
real digifil/TransientX, or a real Slurm cluster.
