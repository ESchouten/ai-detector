# Evals for coding agents

Small tasks that coding agents got wrong in this repository, taken from their history of May to December 2026. Each run starts Claude Code in a fresh copy of the repository and checks what it did. Use them to see whether a change to [AGENTS.md](../AGENTS.md) helps.

```sh
python3 evals/run.py                                   # every case, five times
python3 evals/run.py pinned-uv --trials 10             # one case
python3 evals/run.py --without-instructions            # the same without the instruction files
```

It needs Python 3.12, uv and a signed-in `claude`, and uses your subscription. It reads the instruction files as they are in your working tree, committed or not, so edit, run and compare. The rest of the copy is your last commit. The transcripts stay in the folder that the last line names.

The commands run in Claude Code's sandbox, which cannot write outside the copy. Programs that a case needs in a certain state, such as another version of uv, are small stand-ins that its `setup` writes.

## Adding a case

Add a block to [cases.toml](cases.toml); the comments at its top explain each field. Take the prompt from what someone really asked, without a hint at the mistake, and run it with `--without-instructions` first: a case that never fails measures nothing. Agent history can hold camera logins and tokens. Write the case anew and never paste from a transcript.
