# web-decision

Run curated decision models in the browser with pinned TVM WebGPU assets.

Install the package:

```sh
npm install web-decision
```

Load a model by its ID. Use `listModels()` to see the curated models supported by your installed version.

```ts
import {loadDecisionModel} from 'web-decision';

const model = await loadDecisionModel({modelId: 'kanana-2-v-decide-3b-2611'});
try {
  const result = await model.systemOne({
    state: 'A customer reports a duplicate card charge.',
    questions: {
      team: {
        type: 'choice',
        instructions: 'Which team should review this?',
        criteria: {billing: 'Billing', fraud: 'Fraud'}
      }
    }
  });
  const answer = result.answers.team;
  if (answer?.type === 'choice') console.log(answer.choice);
} finally {
  await model.dispose();
}
```

`listModels()` and `describeModel(id)` expose the curated catalog. Model assets are pinned and can be cached for offline reuse; caller-supplied model URLs are not accepted.

See the [basic example](examples/basic/README.md), [package guide](packages/web-decision/README.md), and [release procedure](.github/RELEASING.md).
