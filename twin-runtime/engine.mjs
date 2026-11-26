import * as ort from './ort.wasm.min.mjs';
import {Tokenizer} from './tokenizers.min.mjs';

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL('.', import.meta.url).href;

async function loadJSON(name) {
  const response = await fetch(new URL(name, import.meta.url));
  if (!response.ok) throw new Error(`Could not load ${name}`);
  return response.json();
}

async function loadCompressed(name) {
  const response = await fetch(new URL(name, import.meta.url));
  if (!response.ok || !response.body) throw new Error(`Could not load ${name}`);
  const decoded = response.body.pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(decoded).arrayBuffer());
}

async function loadEngine() {
  const [model, wasm, tokenizerData, config, questions] = await Promise.all([
    loadCompressed('model.onnx.gz'), loadCompressed('ort-wasm-simd-threaded.wasm.gz'),
    loadJSON('tokenizer.json'), loadJSON('tokenizer_config.json'), loadJSON('questions.json'),
  ]);
  ort.env.wasm.wasmBinary = wasm;
  const session = await ort.InferenceSession.create(model, {executionProviders: ['wasm']});
  const tokenizer = new Tokenizer(tokenizerData, config);
  const samples = Object.entries(questions).flatMap(([topic, phrases]) => phrases.map(phrase => [topic, phrase]));

  async function encode(phrases) {
    const sequences = phrases.map(phrase => {
      const ids = tokenizer.encode(phrase, {add_special_tokens: true}).ids;
      return ids.length > 128 ? [...ids.slice(0, 127), ids.at(-1)] : ids;
    });
    const width = Math.max(...sequences.map(ids => ids.length));
    const shape = [sequences.length, width];
    const inputIds = new BigInt64Array(sequences.length * width);
    const mask = new BigInt64Array(inputIds.length);
    sequences.forEach((ids, row) => ids.forEach((id, column) => {
      const index = row * width + column;
      inputIds[index] = BigInt(id);
      mask[index] = 1n;
    }));
    const result = await session.run({
      input_ids: new ort.Tensor('int64', inputIds, shape),
      attention_mask: new ort.Tensor('int64', mask, shape),
      token_type_ids: new ort.Tensor('int64', new BigInt64Array(inputIds.length), shape),
    });
    const output = result[session.outputNames[0]];
    const hidden = output.dims[2];
    const vectors = sequences.map((_, row) => {
      const offset = row * width * hidden;
      const values = output.data.slice(offset, offset + hidden);
      const norm = Math.sqrt(values.reduce((sum, value) => sum + value * value, 0));
      return values.map(value => value / norm);
    });
    for (const tensor of Object.values(result)) tensor.dispose();
    return vectors;
  }

  const vectors = await encode(samples.map(([, phrase]) => phrase));
  return async question => {
    const [query] = await encode([question.replace(/[？?。！! ]+$/u, '') || question]);
    let winner = [];
    let best = .72;
    vectors.forEach((vector, index) => {
      const score = vector.reduce((sum, value, dimension) => sum + value * query[dimension], 0);
      if (score >= best) {
        winner = [samples[index][0]];
        best = score;
      }
    });
    return winner;
  };
}

let engine;
self.onmessage = async ({data: question}) => {
  try {
    engine ||= loadEngine();
    const match = await engine;
    self.postMessage({topics: await match(question)});
  } catch (error) {
    self.postMessage({error: String(error.message || error)});
  }
};
