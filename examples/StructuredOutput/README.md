# Structured Output (Schema-Constrained / Function-Calling Decoding)

Extends [ConstrainedDecoding](../ConstrainedDecoding) from a hardcoded
free-form JSON grammar to a **user-supplied JSON Schema**, the structured-output
/ tool-calling path. `CompileJSONSchemaToGBNF` (in `neural/neuraldecode.pas`)
turns a JSON Schema into a GBNF grammar that the existing `TNNetGrammar`
consumes, and `CreateJSONSchemaConstraint` wraps that grammar in a
`TNNetGrammarConstraint` — the same "allowed next tokens" hook the streamed
generation loop applies to the post-softmax probability row **before** the
sampler.

The schema is a typical tool-call arguments object — think
`get_weather(location, days, unit)`:

```json
{
  "type": "object",
  "properties": {
    "location": { "type": "string" },
    "days":     { "type": "integer" },
    "unit":     { "enum": ["celsius", "fahrenheit"] }
  },
  "required": ["location", "days"],
  "additionalProperties": false
}
```

Because the constraint only ever exposes grammar-legal tokens, even the tiny
**untrained** char-level network here can **only** emit JSON that validates
against the schema: the declared keys in declared order, the right value types
(`location` a string, `days` an integer, `unit` one of the two enum literals),
nothing extra (`additionalProperties:false`), and EOS only once a complete
schema-valid object stands. Every sample is checked back through a fresh
`TNNetGrammar` machine **and** parsed as JSON to prove it.

As in ConstrainedDecoding, a small hand-set bias toward structural characters
(and the closing quote) keeps the sampled values short; it is a stand-in for a
trained model's preferences and plays **no** part in correctness — validity
comes from the compiled grammar alone.

## Supported JSON Schema subset

- `object` with `properties` (in declared order), `required`, and
  `additionalProperties` `true` or `false` (absent counts as `false`)
- `array` with `items`, `minItems`, `maxItems`
- `string`, `number`, `integer`, `boolean`, `null`, and a list of types
- `enum`, `const`, `anyOf`
- `$ref` to `$defs` or `definitions`, also recursive

`JSONSchemaProblem` returns `''` when the grammar holds a value to the whole
schema, else a sentence that names the place and the keyword. Call it first for
a schema from outside: `CompileJSONSchemaToGBNF` also compiles other schemas, but
then the grammar may allow more than the schema.

Typical output:

```
=== Schema-constrained decoding (same net, same sampler) ===
  sample 1: {"location":"...","days":3}
     -> schema-valid: yes; parses as JSON: yes
```

Runs in seconds on CPU.
