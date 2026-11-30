# Model catalog

`model-spec.json` defines the models wired into catalog generation. The generated
`artifacts.lock.json` records their pinned artifact hashes. `model-provenance.json`
links each catalog entry to its provenance and conversion evidence. The generated
public catalog and model ID type include entries with verified provenance; pending
entries are excluded.

Run the catalog check from the repository root:

```sh
pnpm --filter web-decision check:catalog
```

`packages/web-decision/scripts/build-model-catalog.mts` validates the model
specifications, artifact locks, and provenance before regenerating the catalog
and declaration files. Run it without `--check` to update the generated files.
Unknown adapters and non-TVM backends fail validation.

Artifact integrity and runtime evidence are separate checks. A pinned hash does
not establish model quality or verify inference on a particular device. Record
model-specific capabilities and validate the exact release package as described
in the [release procedure](../../../../.github/RELEASING.md).
