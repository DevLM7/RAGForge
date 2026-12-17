import { AutoModelForQuestionAnswering, PreTrainedTokenizer, env } from '@huggingface/transformers'

const noEvidence = "I don't have enough evidence in the indexed documents to answer."
const minimumMargin = 4
let reader

async function loadReader() {
  const assets = new URL('../models/', self.location.href)
  env.allowLocalModels = true
  env.allowRemoteModels = false
  env.localModelPath = assets.href
  const wasm = new URL('ort/', assets)
  Object.assign(env.backends.onnx.wasm, {
    numThreads: 1,
    wasmPaths: {
      mjs: new URL('ort-wasm-simd-threaded.mjs', wasm).href,
      wasm: new URL('ort-wasm-simd-threaded.wasm', wasm).href,
    },
  })
  async function tokenizerFile(name) {
    const response = await fetch(new URL(`tinyroberta/${name}.json`, assets))
    if (!response.ok) throw new Error(`Could not load ${name}`)
    return response.json()
  }
  const [tokenizerData, tokenizerConfig, model] = await Promise.all([
    tokenizerFile('tokenizer'), tokenizerFile('tokenizer_config'),
    AutoModelForQuestionAnswering.from_pretrained('tinyroberta', {device: 'wasm', dtype: 'q8'}),
  ])
  return {tokenizer: new PreTrainedTokenizer(tokenizerData, tokenizerConfig), model}
}

function supportedSpan(question, span, excerpt) {
  const index = excerpt.indexOf(span)
  const beforeSpan = excerpt.slice(0, index)
  const afterSpan = excerpt.slice(index + span.length)
  if ((/[\p{L}\p{N}]$/u.test(beforeSpan) && /^[\p{L}\p{N}]/u.test(span))
    || (/[\p{L}\p{N}]$/u.test(span) && /^[\p{L}\p{N}]/u.test(afterSpan))
    || (/^\d/.test(span) && /\d[,.]$/.test(beforeSpan))
    || (/\d$/.test(span) && /^[,.]\d/.test(afterSpan))) return false
  const years = question.match(/\b(?:19|20)\d{2}\b/g) ?? []
  if (/^\s*when\b/i.test(question) && years.length === 1) {
    if (!span.includes(years[0]) || !/\d{1,2},?\s+\d{4}\b/.test(span)) return false
    if (/\b(?:end|ended|close|closed)\b/i.test(question)) {
      const before = beforeSpan.slice(-75)
      if (!/\b(?:end(?:ed|s|ing)?|clos(?:ed|es|ing))\b[\s:]+(?:on[ \t]+)?$/i.test(before)) return false
    }
  }
  if (/^\s*(?:who|which (?:firm|company|organization))\b/i.test(question)) {
    const lines = excerpt.split(/\r?\n/).filter(line => line.includes(span))
    if (lines.length && lines.every(line => /^\s*(?:report|opinion) (?:of|on)\b/i.test(line))) return false
  }
  return true
}

export async function readAnswer(question, context) {
  const started = performance.now()
  let answer = context.verified ?? noEvidence
  let evidence = context.verified ? context.passages[0] : undefined
  if (!evidence && context.passages.length) {
    reader ??= loadReader().catch(error => {
      reader = undefined
      throw error
    })
    const {tokenizer, model} = await reader
    const datedEvent = /^\s*when\b/i.test(question) && /\b(?:19|20)\d{2}\b/.test(question)
      && /\b(?:end|ended|close|closed)\b/i.test(question)
    let bestMargin = datedEvent ? 3 : minimumMargin
    for (let offset = 0; offset < context.passages.length; offset += 4) {
      const batch = context.passages.slice(offset, offset + 4)
      const inputs = tokenizer(batch.map(() => question), {
        text_pair: batch.map(passage => passage.excerpt),
        padding: true, truncation: true, max_length: 448,
      })
      const {start_logits, end_logits} = await model(inputs)
      const ids = inputs.input_ids.tolist()
      const starts = start_logits.tolist()
      const ends = end_logits.tolist()
      for (const [index, passage] of batch.entries()) {
        const sep = BigInt(tokenizer.sep_token_id)
        const first = ids[index].indexOf(sep) + 2
        const last = ids[index].lastIndexOf(sep)
        if (first < 2 || first >= last) continue
        // SQuAD2 uses the first token to score the no-answer option.
        const noAnswer = starts[index][0] + ends[index][0]
        for (let start = first; start < last; start++) {
          for (let end = start; end < Math.min(last, start + 24); end++) {
            const margin = starts[index][start] + ends[index][end] - noAnswer
            if (margin <= bestMargin) continue
            const span = tokenizer.decode(ids[index].slice(start, end + 1), {
              skip_special_tokens: true, clean_up_tokenization_spaces: false,
            }).trim()
            if (!span || !passage.excerpt.includes(span) || /\[\s*S\s*\d/i.test(span)
              || !supportedSpan(question, span, passage.excerpt)) continue
            bestMargin = margin
            answer = `${span} [S1]`
            evidence = {...passage, label: 'S1'}
          }
        }
      }
    }
  }
  const readerMs = performance.now() - started
  return {
    answer, sources: evidence ? [evidence] : [], retrieved: context.retrieved,
    provider: context.verified ? 'extractive' : 'browser-qa', insufficient: !evidence,
    retrieval_ms: context.retrieval_ms, generation_ms: readerMs,
    total_ms: context.retrieval_ms + readerMs, estimated_input_tokens: 0, usage: null,
  }
}
