export const e4bCohort = {
  scope: 'declared-subset',
  selectionSha256: '9dde7b0e7d4bbc3ccfb40fbe474d5b52eae7b365a321eebe8eff87675b1d8e27',
  ranges: [
    {from: 0, to: 300},
    {from: 430, to: 490}
  ],
  requests: 360,
  questions: 1066,
  sourceRequests: 490,
  sourceQuestions: 1426,
  omitted: {from: 300, to: 430, requests: 130, questions: 360}
} as const;

export const e4bPin = {
  modelId: 'strands-decider-e4b-gemma4-v2-2611',
  tvmVersion: '0.27.0.post1',
  tvmRevision: '7b5acb32bd271342a24130f4ef439ff6c2e52c6c',
  sourceCommit: '2809b3a9c76fabe754b0b652f0078016eb635936',
  archive: {
    sha256: 'df62de77c3439fcff59aeafe6f8303f2252b3e904d64c7bcc85e8832cc41623b',
    packageTreeSha256: '2241fb7b001a2024bcf2a1561abde63ff4923eb3f6b019d750f48b5c225146b9',
    bundleSha256: '3b5288b190d45cfe5457040dd5a8a5a3cf5a928a898b42be2e7adf52ca6580c8',
    packageVersion: '0.9.0',
    packageName: 'web-decision'
  },
  checkpoint: {
    repository: 'StrandsAgents/strands-decider-E4B-gemma4-v2-2611',
    revision: '1717bca732ba4ef8c8c531fbc9875fafaf858811',
    sha256: '125f1bb17ddcc6806b706675840d706b1fbdef9f75a001ee536ab1657e9d5cfd',
    firstRangeSha256: '2bd018544a0259ed90256ad6ee499cb71d432b23bacb74989cf1ca10b413b016'
  },
  inventorySha256: 'e8b4bfa6aaa72f47a34a81c8ed56001a23b094133473014b2819ff1f881ce8ef',
  graphSha256: 'bb28d9dbe1c091b9a22bc1ec8889997547f059e0472edecb0c156422763ffdab',
  native: [
    {
      evidenceSha256: '14f1dc624ef6810f049f4862a19d23450d62c08b07cdfa645f257dab0851530e',
      reportSha256: '2952523cc88b73001c90e3f75154879301712d6f2cdc27b5d02497eddfe06961',
      wasmSha256: 'bb28d9dbe1c091b9a22bc1ec8889997547f059e0472edecb0c156422763ffdab'
    },
    {
      evidenceSha256: '707554e1cdafdb7ff5461b32e1beb0d62c6d73ccc4b2e748cf276ed1b6b83ea1',
      reportSha256: '86fd2bca830b32a49c2af5f9a15903e170e6ff950f596226c39dd2095cbccd4a',
      wasmSha256: 'bb28d9dbe1c091b9a22bc1ec8889997547f059e0472edecb0c156422763ffdab'
    }
  ],
  manifestRawSha256: '820d4c6880dc92da1eebdb0ac9f66edb5881d1ed968ae27f4eb90f3540bc8fe1',
  scorer: {
    path: 'dist/strands-gemma4-v2-CAeirUvs.js',
    sha256: '8817d2a6ca114e1dedf9cf6a83b93b903b3b52d0c14339a135e33c2916513d7b'
  },
  goldenSha256: 'b12c105e1b917fa7d44f370d4fa55f20516b05bef938bea38445637fc8f2d44a',
  cohort: e4bCohort,
  offlineRanges: 10196,
  offlineRangeBytes: 15380227500
} as const;

export const e4bEvidencePath = 'scripts/release/evidence/gemma4-v2-e4b/' + e4bPin.archive.sha256 + '.json';

/** Only independently reviewed standalone raw verifier programs may issue a local receipt. */
export const rawVerifierPins: readonly string[] = [];

/** Reviewed digest of the committed receipt made by the local raw verifier. */
export const reviewedReceiptPins: readonly string[] = [];
