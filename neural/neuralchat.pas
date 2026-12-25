(*
neuralchat
Copyright (C) 2026 Joao Paulo Schwarz Schuler

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License along
with this program; if not, write to the Free Software Foundation, Inc.,
51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.

Coded by Claude (AI).
*)

// neuralchat -- chat templates (the HF transformers apply_chat_template
// equivalent) for the instruct checkpoints whose base architectures the
// importers in neuralpretrained.pas load, so an imported instruct model
// can be prompted with a correctly formatted conversation end to end:
//
//   Messages := [ChatMessage('system', 'Be brief.'),
//                ChatMessage('user', 'Hi!')];
//   Prompt := ApplyChatTemplate(cfChatML, Messages, {AddGenPrompt=}true);
//   Ids    := EncodeChat(Tokenizer, cfChatML, Messages, true);
//
// Full Jinja2 is OUT OF SCOPE. Instead the seven well-known turn formats
// are hardcoded and pinned, byte for byte, against ground truth produced
// by rendering the AUTHENTIC published chat_template Jinja strings with
// the exact transformers Jinja environment (trim_blocks + lstrip_blocks;
// see tools/chat_template_fixture.py and
// tests/fixtures/chat_template_cases.json):
//
//   cfChatML  <|im_start|>role\n...<|im_end|>\n     Qwen2/Qwen2.5/Qwen3,
//             Yi and the wider ChatML family. The Qwen templates only add
//             a default system message on top -- pass one explicitly for
//             byte parity with Qwen's apply_chat_template.
//   cfLlama2  <s>[INST] ... [/INST] answer </s>     Llama-2-chat; the
//             system message is folded into the first user turn inside
//             <<SYS>>\n...\n<</SYS>>\n\n; contents are stripped; roles
//             must alternate user/assistant (raises otherwise, like HF).
//   cfLlama3  <|begin_of_text|><|start_header_id|>role<|end_header_id|>
//             \n\ncontent<|eot_id|>                  Llama-3/3.1-Instruct.
//   cfZephyr  <|role|>\ncontent</s>\n                zephyr-7b-beta and
//             TinyLlama-1.1B-Chat (identical template); unknown roles are
//             silently skipped (HF template has no else branch).
//   cfGemma   <bos><start_of_turn>user|model\n...<end_of_turn>\n
//             gemma-it (1/2/3 share the turn format). NO system role --
//             raises like the HF template; roles must alternate.
//   cfPhi3    <|role|>\ncontent<|end|>\n             Phi-3-mini-instruct;
//             without a generation prompt the HF template appends
//             <|endoftext|>.
//   cfMistral <s>[INST] ... [/INST]answer</s>        Mistral-7B-Instruct
//             v0.1/v0.2; NO system role and strict alternation (raises).
//   cfDeepSeek <｜begin▁of▁sentence｜>system User: ...\n\n
//             Assistant: answer<｜end▁of▁sentence｜>        DeepSeek-V2/V3-Chat;
//             the bos / end-of-sentence tokens use the fullwidth pipe
//             U+FF5C and the one-eighth block U+2581; system content is
//             emitted verbatim with no role tag; generation prompt is the
//             bare 'Assistant:'. No content strip; no role alternation check.
//   cfPhi4Mini <|system|>...<|end|><|user|>...<|end|><|assistant|>
//             Phi-4-mini-instruct ChatML-style tool-aware template; like
//             cfPhi3 but the tags carry NO trailing newline and there is no
//             eos fallback when add_generation_prompt is false.
//   cfQwen    Identical ChatML turn format to cfChatML, but reproduces the
//             Qwen2.5/Qwen2/Qwen3-Instruct default-system injection: when the
//             conversation has NO leading system message, a default
//             '<|im_start|>system\nYou are Qwen, created by Alibaba Cloud.
//             You are a helpful assistant.<|im_end|>\n' header is emitted
//             first (matching apply_chat_template byte for byte). A system
//             message supplied explicitly is NOT duplicated.
//   cfQwen3_5 Qwen3.5/Qwen3.6 ChatML variant (Qwen3.6-27B / Qwen3.6-35B-A3B
//             share the template): contents are |trim'ed, the generation
//             prompt is '<|im_start|>assistant\n<think>\n' (the reasoning
//             block is pre-opened), and assistant history before the last
//             user query has its <think>...</think> stripped while later
//             assistant turns keep the reasoning re-framed as '<think>\n' +
//             reasoning + '\n</think>\n\n' + content. No default system.
//   cfGemma4  <bos><|turn>system\n...<turn|>\n<|turn>user|model\n...<turn|>\n
//             Gemma 4 / MedGemma 2 (gemma-4-*-it, medgemma-2-*-it). A
//             system (or developer) FIRST message becomes the system turn;
//             contents are trimmed; model history has its
//             <|channel>...<channel|> thinking blocks stripped; consecutive
//             assistant messages share one model turn. No tools; thinking
//             (enable_thinking, '<|think|>' atop the system turn) follows
//             the reasoning effort, off by default as in HF. Coded by Claude
//             (AI).
//   cfQwen3_8 Qwen3.8 ChatML variant (Qwen3.8-27B): the cfQwen3_5 frame with
//             three template changes. A reasoning-effort instruction leads
//             the system message (or stands in for it when the conversation
//             has none), thinking is PRESERVED in every assistant history
//             turn, and reasoning is read only from a reasoning_content
//             field - so a plain content string renders under an EMPTY
//             '<think>\n\n</think>\n\n' block.
//
// Two HF apply_chat_template options are also reproduced (additively, via the
// TChatTemplateOptions record overload + EncodeChatWithMask):
//   * ContinueFinalMessage -- the final (assistant) message is a PREFIX to be
//     continued, so no end-of-turn token / generation prompt is appended after
//     it; generation resumes mid-message. Implemented exactly like HF: render
//     with add_generation_prompt forced off, then truncate after the final
//     message content and rstrip.
//   * ReturnAssistantTokensMask -- EncodeChatWithMask returns a parallel 0/1
//     mask flagging the token span of every assistant message's CONTENT (the
//     {% generation %} span in HF), for SFT loss masking.
//
// Auto-detection does NOT interpret Jinja: DetectChatFormat fingerprints
// the chat_template string from tokenizer_config.json by its distinctive
// control tokens (e.g. '<|im_start|>' -> cfChatML) and the explicit
// format parameter is the fallback for anything unrecognized.

unit neuralchat;
{$include neuralnetwork.inc}
{$H+}

interface

uses
  Classes, SysUtils, neuralvolume, neuralhftokenizer;

const
  // What the Qwen3 family's generation prompt ends with under
  // enable_thinking=false: an empty, already closed reasoning block.
  csQwenThinkClosed = '<think>' + #10#10 + '</think>' + #10#10;
  // The marks around a Gemma 4 thinking block: '<|channel>thought ... <channel|>'.
  csGemma4ThinkingStart = '<|channel>';
  csGemma4ThinkingEnd = '<channel|>';

type
  ENeuralChatError = class(Exception);
  // Raised by the mini-Jinja interpreter on an unsupported construct or a
  // template-side raise_exception(...) call. A subclass of ENeuralChatError
  // so callers that already catch ENeuralChatError keep working.
  EChatTemplateError = class(ENeuralChatError);

  TNeuralChatFormat = (
    cfUnknown,
    cfChatML,   // Qwen / Yi / ChatML family
    cfLlama2,   // Llama-2-chat [INST] + <<SYS>>
    cfLlama3,   // Llama-3-Instruct header format
    cfZephyr,   // zephyr-7b-beta / TinyLlama-1.1B-Chat
    cfGemma,    // gemma-it <start_of_turn>
    cfPhi3,     // Phi-3-mini-instruct <|user|>...<|end|>
    cfMistral,  // Mistral-7B-Instruct [INST] without system
    cfDeepSeek, // DeepSeek-V2/V3-Chat <｜begin▁of▁sentence｜>User: ...
    cfPhi4Mini, // Phi-4-mini-instruct ChatML-style (no-newline tags)
    cfQwen,     // Qwen2.5/Qwen-style ChatML + default-system injection
    cfLlava,    // LLaVA-1.5 vicuna-style multimodal: a system preamble then
                // "USER: <content> ASSISTANT: <content></s>" turns. The user
                // turn carries the "<image>\n" placeholder (the importer's
                // image_token); EncodeChat / the demo expand it to the
                // projected visual tokens. Coded by Claude (AI).
    cfQwen3_5,  // Qwen3.5/Qwen3.6 ChatML variant: every content is |trim'ed,
                // the generation prompt pre-opens the reasoning block
                // ('<|im_start|>assistant\n<think>\n'), and assistant history
                // BEFORE the last user query has its <think>...</think> block
                // stripped while assistant turns AFTER it keep the reasoning
                // re-framed as '<think>\n' + reasoning + '\n</think>\n\n' +
                // content. No default system message. Coded by Claude (AI).
    cfQwen3_8,  // Qwen3.8 ChatML variant: the cfQwen3_5 frame plus the
                // reasoning-effort system header, thinking PRESERVED in
                // every assistant history turn, and an EMPTY <think> block
                // framing every assistant content (reasoning comes from a
                // reasoning_content field, never from the content itself).
                // Coded by Claude (AI).
    cfGemma4    // Gemma 4 / MedGemma 2 <|turn>role ... <turn|>, with a real
                // system turn. Coded by Claude (AI).
  );

  TChatMessage = record
    Role: string;    // 'system' | 'user' | 'assistant'
    Content: string;
    // Control tokens in front of Content, for a user message only: the places
    // of its attachments. With PlainTextContent they stay control tokens.
    LeadingTokens: TStringArray;
  end;
  TChatMessages = array of TChatMessage;

  // How much reasoning the prompt asks for. reLow/reMedium/reXHigh are the
  // HF reasoning_effort values of the Qwen3.8 template; reOff is what Qwen
  // and Gemma 4 spell enable_thinking=false (Qwen's generation prompt closes
  // the reasoning block immediately instead of opening it). reDefault is the
  // template's own HF default (ResolveReasoningEffort): reXHigh for the Qwen
  // formats, reOff for cfGemma4, whose template thinks only when asked. A
  // template with no reasoning control renders the same for every value.
  TChatReasoningEffort = (reOff, reLow, reMedium, reXHigh, reDefault);

  // Optional knobs for the apply_chat_template overload (all default to the
  // v1 behavior, so existing callers are unaffected).
  TChatTemplateOptions = record
    AddGenerationPrompt: boolean;
    // When true, the final message is treated as a prefix to CONTINUE: no
    // end-of-turn token / generation prompt is appended after it. Mutually
    // exclusive with AddGenerationPrompt (HF raises; here ContinueFinalMessage
    // wins and the generation prompt is suppressed).
    ContinueFinalMessage: boolean;
    // Reasoning effort for the formats that carry a reasoning control
    // (cfQwen3_8 for every value, cfQwen3_5 and cfGemma4 for thinking on/off);
    // inert elsewhere. reDefault renders each template's HF default.
    ReasoningEffort: TChatReasoningEffort;
    // EncodeChat only: control-token text in a message's content is encoded as
    // ordinary text; only the template's own markup becomes control tokens.
    PlainTextContent: boolean;
  end;

// Default options: AddGenerationPrompt as given, ContinueFinalMessage off,
// reasoning effort at the HF default, PlainTextContent off.
function ChatTemplateOptions(
  AddGenerationPrompt: boolean = true;
  ContinueFinalMessage: boolean = false;
  ReasoningEffort: TChatReasoningEffort = reDefault;
  PlainTextContent: boolean = false): TChatTemplateOptions;

// The marks of ChatFormat's template that Tokenizer has no added token for,
// separated by ' ': ordinary text, which PlainTextContent cannot tell from
// the same text in a message. '' when every mark is a control token.
function OrdinaryTextMarkup(Tokenizer: TNeuralHFTokenizer;
  ChatFormat: TNeuralChatFormat): string;

// Convenience constructor: ChatMessage('user', 'Hi!').
function ChatMessage(const Role, Content: string): TChatMessage;

// Instructions as the system turn before a user turn with UserText, or both in
// one user turn for a chat format that refuses a system turn (gemma, mistral).
function InstructedChatMessages(ChatFormat: TNeuralChatFormat;
  const Instructions, UserText: string): TChatMessages;

// Renders the conversation in the given format. AddGenerationPrompt
// appends the assistant turn opener so the model continues as the
// assistant (formats where the template ignores the flag -- cfLlama2,
// cfMistral -- behave like HF: the [/INST] tail already cues the model).
// Raises ENeuralChatError exactly where the HF template raises
// (cfGemma system turn, cfLlama2/cfGemma/cfMistral role alternation,
// cfMistral non-user/assistant role).
function ApplyChatTemplate(ChatFormat: TNeuralChatFormat;
  const Messages: array of TChatMessage;
  AddGenerationPrompt: boolean = true): string; overload;

// Options overload: same renderers, plus ContinueFinalMessage (the final
// message is continued, so the trailing end-of-turn token / generation prompt
// is omitted -- matching HF apply_chat_template(continue_final_message=True)).
function ApplyChatTemplate(ChatFormat: TNeuralChatFormat;
  const Messages: array of TChatMessage;
  const Options: TChatTemplateOptions): string; overload;

// Resolves an arbitrary chat_template string to a rendered prompt. First
// tries DetectChatFormat: a recognized family routes to the fast hardcoded
// renderer (ignoring the supplied template body). Otherwise the mini-Jinja
// interpreter renders the template directly (the v2 fallback path), with
// BosToken/EosToken substituted for {{ bos_token }}/{{ eos_token }}. Raises
// EChatTemplateError on an unsupported Jinja construct.
function ApplyChatTemplateString(const ChatTemplate: string;
  const Messages: array of TChatMessage;
  AddGenerationPrompt: boolean = true;
  const BosToken: string = ''; const EosToken: string = ''): string;

// 'chatml' <-> cfChatML etc; ChatFormatFromName returns cfUnknown for
// unrecognized names.
function ChatFormatName(ChatFormat: TNeuralChatFormat): string;
function ChatFormatFromName(const Name: string): TNeuralChatFormat;

// DeepSeek's end-of-sentence token, which closes every assistant turn (a
// function: other units would see an exported constant re-encoded).
function DeepSeekEndOfSentence(): string;

// 'off' | 'low' | 'medium' | 'xhigh' | 'default' <-> TChatReasoningEffort.
// ReasoningEffortFromName returns false and leaves Effort untouched when the
// name is none of the five.
function ReasoningEffortName(ReasoningEffort: TChatReasoningEffort): string;
function ReasoningEffortFromName(const Name: string;
  out ReasoningEffort: TChatReasoningEffort): boolean;

// True when ChatFormat's template reacts to the reasoning effort at all:
// cfQwen3_8 to every value, cfQwen3_5 and cfGemma4 to thinking on (any value
// but reOff) or off. Every other format renders identically whatever the
// effort, so a caller can say so.
function FormatHasReasoningControl(ChatFormat: TNeuralChatFormat): boolean;

// reDefault resolved to the value ChatFormat's HF template uses when the
// caller passes nothing: reOff for cfGemma4 (enable_thinking defaults to
// false), reXHigh for every other format. Other values come back unchanged.
function ResolveReasoningEffort(ChatFormat: TNeuralChatFormat;
  ReasoningEffort: TChatReasoningEffort): TChatReasoningEffort;

// Fingerprints a chat_template Jinja string (no Jinja interpretation --
// substring matching on the distinctive control tokens). cfUnknown when
// nothing matches.
function DetectChatFormat(const ChatTemplate: string): TNeuralChatFormat;

// Reads the raw chat_template string from a HF tokenizer_config.json
// ('' when the file has none). The newer list-of-named-templates form
// ([{"name": ..., "template": ...}]) resolves to the 'default' entry or,
// absent one, the first entry. When tokenizer_config.json carries no
// chat_template field, newer transformers exports it to a sibling
// chat_template.jinja in the same directory; that file is read as the
// fallback.
function LoadChatTemplateString(const TokenizerConfigFile: string): string;

// LoadChatTemplateString + DetectChatFormat in one call.
function DetectChatFormatFromConfigFile(
  const TokenizerConfigFile: string): TNeuralChatFormat;

// Mini-Jinja subset INTERPRETER (chat templates v2). Renders an HF
// chat_template Jinja string directly, for checkpoints whose template does
// NOT match any hardcoded TNeuralChatFormat. This is the fallback path: it
// reproduces, byte for byte, the output of every hardcoded format when fed
// that family's authentic chat_template string, and raises a clean
// EChatTemplateError on any construct outside the supported subset (rather
// than silently emitting garbage).
//
// Supported constructs (the union actually used by the real published HF
// chat templates this repo bundles):
//   * {{ expr }} output, {%- / -%} whitespace control, and the implicit
//     trim_blocks + lstrip_blocks transformers uses by default.
//   * {% for x in seq %}...{% endfor %} over messages (and message slices),
//     with loop.index0 / loop.index / loop.first / loop.last.
//   * {% if c %}...{% elif c %}...{% else %}...{% endif %}.
//   * {% set name = expr %} (incl. list slices like messages[1:]).
//   * Variable / index / attribute access: messages, messages[0],
//     message['role'], message.content, message['content'], loop.last.
//   * Specials add_generation_prompt, bos_token, eos_token.
//   * Operators: + (string concat / int add), ~ (concat), % (mod),
//     == != < <= > >= , and / or / not , 'is defined'.
//   * String/int/bool literals (true/false), parentheses.
//   * Filters .strip() / | trim, | default(value), and the
//     raise_exception('msg') call (raises EChatTemplateError).
// Anything else raises EChatTemplateError.
function RenderChatTemplate(const Template: string;
  const Messages: array of TChatMessage;
  AddGenerationPrompt: boolean;
  const BosToken: string = ''; const EosToken: string = ''): string;

// ApplyChatTemplate followed by Tokenizer.Encode. The rendered template
// embeds control tokens (<|im_start|>, <s>, ...) as TEXT; the tokenizer
// matches them verbatim through its added-tokens mechanism, so they map
// to single ids exactly when they exist as added tokens in tokenizer.json
// (true for every supported instruct family).
procedure EncodeChat(Tokenizer: TNeuralHFTokenizer;
  ChatFormat: TNeuralChatFormat; const Messages: array of TChatMessage;
  AddGenerationPrompt: boolean; Ids: TIntegerList); overload;
function EncodeChat(Tokenizer: TNeuralHFTokenizer;
  ChatFormat: TNeuralChatFormat; const Messages: array of TChatMessage;
  AddGenerationPrompt: boolean = true): TNeuralIntegerArray; overload;

// Options overload: EncodeChat carrying the reasoning effort (and the other
// TChatTemplateOptions knobs) through to the renderer.
function EncodeChat(Tokenizer: TNeuralHFTokenizer;
  ChatFormat: TNeuralChatFormat; const Messages: array of TChatMessage;
  const Options: TChatTemplateOptions): TNeuralIntegerArray; overload;

// EncodeChat that also returns a parallel 0/1 assistant-tokens mask: mask[i]=1
// iff token i belongs to the CONTENT of an assistant message (HF's
// return_assistant_tokens_mask / {% generation %} span), so it can drive SFT
// loss masking. Length(AssistantMask) = Length(result ids). The mask is built
// from the character spans the renderer assigns to each assistant message's
// content. The rendered prompt is encoded in segments split at the span
// boundaries (each segment encoded independently), so the mask is exact for
// any tokenizer; note that this segmented encoding can differ by a token or
// two from a single whole-string Encode when a BPE merge would have spanned a
// segment boundary -- use the returned ids, not a separate EncodeChat call.
function EncodeChatWithMask(Tokenizer: TNeuralHFTokenizer;
  ChatFormat: TNeuralChatFormat; const Messages: array of TChatMessage;
  AddGenerationPrompt: boolean;
  out AssistantMask: TNeuralIntegerArray): TNeuralIntegerArray;

implementation

uses
  StrUtils, fpjson;

const
  csAlternateError =
    'Conversation roles must alternate user/assistant/user/assistant/...';
  // DeepSeek special tokens: '<' + U+FF5C + 'begin' + U+2581 + 'of' +
  // U+2581 + 'sentence' + U+FF5C + '>' (and 'end' for the eos). Written as
  // raw UTF-8 byte sequences so the source stays encoding-agnostic.
  csPipe = #$EF#$BD#$9C;    // U+FF5C FULLWIDTH VERTICAL LINE
  csBlock = #$E2#$96#$81;   // U+2581 LOWER ONE EIGHTH BLOCK
  csDeepSeekBos =
    '<' + csPipe + 'begin' + csBlock + 'of' + csBlock + 'sentence' +
    csPipe + '>';
  csDeepSeekEos =
    '<' + csPipe + 'end' + csBlock + 'of' + csBlock + 'sentence' +
    csPipe + '>';

// Python str.strip() / Jinja "| trim" equivalent: trims ASCII whitespace
// only (space, \t, \n, \r, \v, \f), NOT the other control chars that
// Pascal's Trim also eats.
function PyStrip(const S: string): string;
var
  First, Last: integer;
begin
  First := 1;
  Last := Length(S);
  while (First <= Last) and (S[First] in [' ', #9, #10, #13, #11, #12]) do
    Inc(First);
  while (Last >= First) and (S[Last] in [' ', #9, #10, #13, #11, #12]) do
    Dec(Last);
  Result := Copy(S, First, Last - First + 1);
end;

function ChatMessage(const Role, Content: string): TChatMessage;
begin
  Result.Role := Role;
  Result.Content := Content;
  Result.LeadingTokens := nil;
end;

function InstructedChatMessages(ChatFormat: TNeuralChatFormat;
  const Instructions, UserText: string): TChatMessages;
begin
  if ChatFormat in [cfGemma, cfMistral] then
    Exit([ChatMessage('user', Instructions + #10#10 + UserText)]);
  Result := [ChatMessage('system', Instructions), ChatMessage('user', UserText)];
end;

function ChatTemplateOptions(
  AddGenerationPrompt: boolean = true;
  ContinueFinalMessage: boolean = false;
  ReasoningEffort: TChatReasoningEffort = reDefault;
  PlainTextContent: boolean = false): TChatTemplateOptions;
begin
  Result.PlainTextContent := PlainTextContent;
  Result.AddGenerationPrompt := AddGenerationPrompt;
  Result.ContinueFinalMessage := ContinueFinalMessage;
  Result.ReasoningEffort := ReasoningEffort;
end;

function ReasoningEffortName(ReasoningEffort: TChatReasoningEffort): string;
begin
  case ReasoningEffort of
    reOff: Result := 'off';
    reLow: Result := 'low';
    reMedium: Result := 'medium';
    reXHigh: Result := 'xhigh';
    else Result := 'default';
  end;
end;

function ReasoningEffortFromName(const Name: string;
  out ReasoningEffort: TChatReasoningEffort): boolean;
var
  Lowered: string;
begin
  Lowered := LowerCase(Trim(Name));
  Result := true;
  if Lowered = 'off' then ReasoningEffort := reOff
  else if Lowered = 'low' then ReasoningEffort := reLow
  else if Lowered = 'medium' then ReasoningEffort := reMedium
  else if Lowered = 'xhigh' then ReasoningEffort := reXHigh
  else if Lowered = 'default' then ReasoningEffort := reDefault
  else Result := false;
end;

function FormatHasReasoningControl(ChatFormat: TNeuralChatFormat): boolean;
begin
  Result := (ChatFormat = cfQwen3_5) or (ChatFormat = cfQwen3_8) or
    (ChatFormat = cfGemma4);
end;

function ResolveReasoningEffort(ChatFormat: TNeuralChatFormat;
  ReasoningEffort: TChatReasoningEffort): TChatReasoningEffort;
begin
  Result := ReasoningEffort;
  if Result = reDefault then
  begin
    if ChatFormat = cfGemma4 then Result := reOff
    else Result := reXHigh;
  end;
end;

// The Qwen2.5/Qwen default system message, injected verbatim when the
// conversation has no leading system turn (apply_chat_template parity).
const
  csQwenDefaultSystem =
    'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.';

// The LLaVA-1.5 (vicuna v1) default system preamble, emitted before the first
// turn when the conversation has no leading system message (llava_v1
// conv_template parity).
const
  csLlavaDefaultSystem =
    'A chat between a curious human and an artificial intelligence ' +
    'assistant. The assistant gives helpful, detailed, and polite answers ' +
    'to the human''s questions.';

function ChatFormatName(ChatFormat: TNeuralChatFormat): string;
begin
  case ChatFormat of
    cfChatML: Result := 'chatml';
    cfLlama2: Result := 'llama2';
    cfLlama3: Result := 'llama3';
    cfZephyr: Result := 'zephyr';
    cfGemma: Result := 'gemma';
    cfPhi3: Result := 'phi3';
    cfMistral: Result := 'mistral';
    cfDeepSeek: Result := 'deepseek';
    cfPhi4Mini: Result := 'phi4mini';
    cfQwen: Result := 'qwen';
    cfLlava: Result := 'llava';
    cfQwen3_5: Result := 'qwen3_5';
    cfQwen3_8: Result := 'qwen3_8';
    cfGemma4: Result := 'gemma4';
    else Result := 'unknown';
  end;
end;

function ChatFormatFromName(const Name: string): TNeuralChatFormat;
var
  Lowered: string;
begin
  Lowered := LowerCase(Name);
  if Lowered = 'chatml' then Result := cfChatML
  else if Lowered = 'llama2' then Result := cfLlama2
  else if Lowered = 'llama3' then Result := cfLlama3
  else if Lowered = 'zephyr' then Result := cfZephyr
  else if Lowered = 'gemma' then Result := cfGemma
  else if Lowered = 'phi3' then Result := cfPhi3
  else if Lowered = 'mistral' then Result := cfMistral
  else if Lowered = 'deepseek' then Result := cfDeepSeek
  else if Lowered = 'phi4mini' then Result := cfPhi4Mini
  else if Lowered = 'qwen' then Result := cfQwen
  else if Lowered = 'llava' then Result := cfLlava
  else if Lowered = 'qwen3_5' then Result := cfQwen3_5
  else if Lowered = 'qwen3_8' then Result := cfQwen3_8
  else if Lowered = 'gemma4' then Result := cfGemma4
  else Result := cfUnknown;
end;

function DetectChatFormat(const ChatTemplate: string): TNeuralChatFormat;
begin
  // ordered by specificity: every fingerprint below is unique to its
  // family among the published templates (cfZephyr and cfPhi3 share
  // '<|user|>', so cfPhi3's '<|end|>' is tested first; '[INST]' is
  // shared by cfLlama2 and cfMistral, so cfLlama2's '<<SYS>>' wins).
  // Qwen is ChatML PLUS the default-system literal; test it first so the
  // generic '<|im_start|>' branch does not swallow it. The unique fingerprint
  // is the 'You are Qwen, created by Alibaba Cloud' default-system string the
  // Qwen2/2.5/3 templates embed for the no-system case.
  // Qwen3.5/3.6 is ChatML-framed too; its template is the only ChatML-family
  // one that carries the 'preserve_thinking' flag identifier, or (in the
  // Qwen3.5-0.8B release revision, which has no 'preserve_thinking') the
  // XML-ish '<function=' tool-call literal beside 'enable_thinking'; both are
  // tested before the cfQwen literal and the generic '<|im_start|>' branch.
  // Older Qwen2/2.5/3 templates have neither, so their detection is unchanged.
  // Qwen3.8 keeps 'preserve_thinking' and adds the 'reasoning_effort'
  // identifier, which no earlier Qwen template has, so it is tested first.
  if (Pos('<|im_start|>', ChatTemplate) > 0) and
    (Pos('reasoning_effort', ChatTemplate) > 0) then
    Result := cfQwen3_8
  else if (Pos('<|im_start|>', ChatTemplate) > 0) and
    ((Pos('preserve_thinking', ChatTemplate) > 0) or
     ((Pos('<function=', ChatTemplate) > 0) and
      (Pos('enable_thinking', ChatTemplate) > 0))) then
    Result := cfQwen3_5
  else if (Pos('<|im_start|>', ChatTemplate) > 0) and
    (Pos('You are Qwen, created by Alibaba Cloud', ChatTemplate) > 0) then
    Result := cfQwen
  else if Pos('<|im_start|>', ChatTemplate) > 0 then Result := cfChatML
  else if Pos('<|start_header_id|>', ChatTemplate) > 0 then
    Result := cfLlama3
  else if Pos('<<SYS>>', ChatTemplate) > 0 then Result := cfLlama2
  else if Pos('<start_of_turn>', ChatTemplate) > 0 then Result := cfGemma
  // Gemma 4 replaced <start_of_turn>/<end_of_turn> with the asymmetric
  // '<|turn>' / '<turn|>' pair, which no other family uses.
  else if Pos('<|turn>', ChatTemplate) > 0 then Result := cfGemma4
  // DeepSeek: either the rendered begin-of-sentence token (fullwidth pipe
  // U+FF5C + block U+2581) or, in the raw Jinja (where the token hides
  // behind {{ bos_token }}), the distinctive 'User: '/'Assistant: ' prefix
  // literal pair is unique to the family.
  else if (Pos(csDeepSeekBos, ChatTemplate) > 0) or
    ((Pos('''User: ''', ChatTemplate) > 0) and
     (Pos('''Assistant: ''', ChatTemplate) > 0)) then Result := cfDeepSeek
  // cfPhi3 and cfPhi4Mini share <|user|> + <|end|>; cfPhi3's tags carry a
  // trailing newline ('<|user|>\n'), cfPhi4Mini's do not -- test cfPhi3
  // first so the Phi-4-mini no-newline ChatML lands in its own branch.
  else if (Pos('<|end|>', ChatTemplate) > 0) and
    ((Pos('<|user|>' + #10, ChatTemplate) > 0) or
     (Pos('<|user|>'' + ''' + #10, ChatTemplate) > 0)) then Result := cfPhi3
  else if (Pos('<|end|>', ChatTemplate) > 0) and
    (Pos('<|user|>', ChatTemplate) > 0) then Result := cfPhi4Mini
  else if Pos('<|user|>', ChatTemplate) > 0 then Result := cfZephyr
  else if Pos('[INST]', ChatTemplate) > 0 then Result := cfMistral
  else Result := cfUnknown;
end;

// Reads an entire file into a string (raw bytes, no encoding translation).
function ReadFileToString(const FileName: string): string;
var
  FS: TFileStream;
begin
  Result := '';
  RaiseIfGitLfsPointer(FileName, ENeuralChatError);
  FS := TFileStream.Create(FileName, fmOpenRead or fmShareDenyWrite);
  try
    SetLength(Result, FS.Size);
    if FS.Size > 0 then FS.ReadBuffer(Result[1], FS.Size);
  finally
    FS.Free;
  end;
end;

// Extracts the chat_template field from an already-loaded tokenizer_config
// JSON string ('' when absent).
function ExtractChatTemplateFromJson(const RawJson, ConfigFile: string): string;
var
  Root, Node, Entry: TJSONData;
  Arr: TJSONArray;
  Cnt, ArrCount, ArrCountM1: integer;
begin
  Result := '';
  // same fpjson stance as neuralhftokenizer: decode \uXXXX up front and
  // parse raw so non-ASCII survives without a widestring manager.
  Root := HFParseJSONRaw(HFDecodeUnicodeEscapes(RawJson), ConfigFile);
  try
    if not (Root is TJSONObject) then
      raise ENeuralChatError.Create(ConfigFile + ': root is not an object');
    Node := TJSONObject(Root).Find('chat_template');
    if (Node = nil) or Node.IsNull then exit;
    if Node is TJSONArray then
    begin // [{"name": ..., "template": ...}, ...]
      Arr := TJSONArray(Node);
      ArrCount := Arr.Count;
      ArrCountM1 := ArrCount - 1;
      for Cnt := 0 to ArrCountM1 do
      begin
        Entry := Arr.Items[Cnt];
        if (Entry is TJSONObject) and
          (TJSONObject(Entry).Get('name', '') = 'default') then
          Exit(TJSONObject(Entry).Get('template', ''));
      end;
      if (Arr.Count > 0) and (Arr.Items[0] is TJSONObject) then
        Result := TJSONObject(Arr.Items[0]).Get('template', '');
    end
    else
      Result := Node.AsString;
  finally
    Root.Free;
  end;
end;

function LoadChatTemplateString(const TokenizerConfigFile: string): string;
var
  JinjaFile: string;
begin
  Result := ExtractChatTemplateFromJson(
    ReadFileToString(TokenizerConfigFile), TokenizerConfigFile);
  if Result <> '' then exit;
  // Newer transformers exports the template to a sibling chat_template.jinja
  // instead of embedding it in tokenizer_config.json. The .jinja file holds
  // the raw Jinja source directly (no JSON wrapper).
  JinjaFile := ExtractFilePath(TokenizerConfigFile) + 'chat_template.jinja';
  if FileExists(JinjaFile) then
    Result := ReadFileToString(JinjaFile);
end;

function DetectChatFormatFromConfigFile(
  const TokenizerConfigFile: string): TNeuralChatFormat;
begin
  Result := DetectChatFormat(LoadChatTemplateString(TokenizerConfigFile));
end;

// One renderer per format; each mirrors its Jinja template line by line
// (the comment above every branch quotes the construct it reproduces).

// One (Start,Length) char span (1-based, like TNeuralTokenOffset) over the
// rendered string, marking an assistant message's CONTENT.
type
  TChatSpan = TNeuralTextSpan;
  TChatSpanArray = TNeuralTextSpanArray;

// Appends a span to the dynamic array.
procedure AddSpan(var Spans: TChatSpanArray; Start, Len: integer);
begin
  if Len <= 0 then exit;
  SetLength(Spans, Length(Spans) + 1);
  Spans[High(Spans)].Start := Start;
  Spans[High(Spans)].Len := Len;
end;

// Appends message content to Rendered and records where it is.
procedure AppendContent(var Rendered: string; const Content: string;
  var ContentSpans: TChatSpanArray);
begin
  AddSpan(ContentSpans, Length(Rendered) + 1, Length(Content));
  Rendered := Rendered + Content;
end;

// The LeadingTokens of a user message as text; '' for the other roles.
function LeadingText(const Message: TChatMessage): string;
var
  Token: string;
begin
  Result := '';
  if Message.Role <> 'user' then exit;
  for Token in Message.LeadingTokens do Result := Result + Token;
end;

// Appends the leading tokens, which are no content, and the content of
// Message; IsStripped strips the two as one text, as the templates do.
procedure AppendMessage(var Rendered: string; const Message: TChatMessage;
  IsStripped: boolean; var ContentSpans: TChatSpanArray);
var
  Leading, Text: string;
begin
  Leading := LeadingText(Message);
  Text := Leading + Message.Content;
  if IsStripped then Text := PyStrip(Text);
  Rendered := Rendered + Leading;
  AppendContent(Rendered, Copy(Text, Length(Leading) + 1, MaxInt),
    ContentSpans);
end;

// Options for the shared ChatML core renderer. Every ChatML-family format
// (cfChatML, cfQwen, cfQwen3_5, cfQwen3_8) is this ONE renderer with
// different options; the defaults (ChatMLCoreOptions) reproduce plain
// cfChatML byte for byte.
type
  // How an assistant turn's reasoning block is rendered.
  TChatThinkStyle = (
    // Classic ChatML / cfQwen: the content is emitted as written.
    tsContentAsIs,
    // Qwen3.5/3.6: <think>...</think> is parsed OUT of the content; turns at
    // or before the last user query lose it, later turns keep it re-framed
    // as '<think>\n' + reasoning + '\n</think>\n\n' + content.
    tsSplitBeforeLastQuery,
    // Qwen3.8: reasoning is never taken from the content, so every assistant
    // turn is framed by an EMPTY '<think>\n\n</think>\n\n' block and the
    // content follows verbatim.
    tsEmptyFrameAlways);

  TChatMLCoreOptions = record
    // cfQwen: prepend the Qwen default-system header when the conversation
    // has no leading system message.
    InjectQwenDefaultSystem: boolean;
    // Qwen3.5/3.6: Jinja |trim on every message content.
    TrimContents: boolean;
    // Appended right after the '<|im_start|>assistant\n' generation prompt
    // ('' for classic ChatML; '<think>\n' for Qwen3.5/3.6 and Qwen3.8,
    // which pre-open the reasoning block).
    GenPromptSuffix: string;
    ThinkStyle: TChatThinkStyle;
    // Qwen3.8: the leading system message is rendered as a header led by
    // ReasoningInstructions, and a system message whose trimmed content is
    // empty is dropped. False = the system message is an ordinary turn.
    ReasoningSystemHeader: boolean;
    // Qwen3.8 reasoning-effort sentence; '' emits no instruction (what the
    // template's 'medium' effort produces).
    ReasoningInstructions: string;
  end;

const
  // The reasoning_effort='xhigh' sentence of the Qwen3.8 template, which is
  // the effort it defaults to. 'medium' resolves to no sentence at all.
  csQwen3_8XHighReasoning =
    'Reasoning effort is set to xhigh. Please think carefully through the ' +
    'task, validate key assumptions, consider plausible alternatives, and ' +
    'prioritize correctness, consistency, and clarity in the final answer.';
  csQwen3_8LowReasoning =
    'Reasoning effort is set to low. Keep your thinking brief and focused, ' +
    'moving directly to the conclusion without unnecessary elaboration.';
  // Generation-prompt suffix of the Qwen thinking templates with reasoning
  // OPENED (every effort but reOff); csQwenThinkClosed is the reOff one.
  csQwenThinkOpen = '<think>' + #10;

// Plain-ChatML defaults (cfChatML with InjectQwenDefaultSystem=false,
// cfQwen with true).
function ChatMLCoreOptions(InjectQwenDefaultSystem: boolean): TChatMLCoreOptions;
begin
  Result.InjectQwenDefaultSystem := InjectQwenDefaultSystem;
  Result.TrimContents := false;
  Result.GenPromptSuffix := '';
  Result.ThinkStyle := tsContentAsIs;
  Result.ReasoningSystemHeader := false;
  Result.ReasoningInstructions := '';
end;

// The Qwen3.5/Qwen3.6 option set (see the chat_template.jinja pinned in
// tests/fixtures/qwen3_5_chat_template.jinja). That template has no
// reasoning_effort, so only reOff (its enable_thinking=false) changes it.
function Qwen3_5CoreOptions(
  ReasoningEffort: TChatReasoningEffort): TChatMLCoreOptions;
begin
  Result := ChatMLCoreOptions({InjectQwenDefaultSystem=}false);
  Result.TrimContents := true;
  if ReasoningEffort = reOff then
    Result.GenPromptSuffix := csQwenThinkClosed
  else
    Result.GenPromptSuffix := csQwenThinkOpen;
  Result.ThinkStyle := tsSplitBeforeLastQuery;
end;

// The Qwen3.8 option set (see the chat_template.jinja pinned in
// tests/fixtures/qwen3_8_chat_template.jinja). Thinking off also drops the
// effort sentence: the template resolves the instructions only when
// enable_thinking is on.
function Qwen3_8CoreOptions(
  ReasoningEffort: TChatReasoningEffort): TChatMLCoreOptions;
begin
  Result := ChatMLCoreOptions({InjectQwenDefaultSystem=}false);
  Result.TrimContents := true;
  Result.ThinkStyle := tsEmptyFrameAlways;
  Result.ReasoningSystemHeader := true;
  case ReasoningEffort of
    reOff:
      Result.GenPromptSuffix := csQwenThinkClosed;
    reLow:
      begin
        Result.GenPromptSuffix := csQwenThinkOpen;
        Result.ReasoningInstructions := csQwen3_8LowReasoning;
      end;
    reMedium:
      Result.GenPromptSuffix := csQwenThinkOpen;
    else
      begin
        Result.GenPromptSuffix := csQwenThinkOpen;
        Result.ReasoningInstructions := csQwen3_8XHighReasoning;
      end;
  end;
end;

// Removes leading (Lead=true) / trailing (Lead=false) newline chars ONLY --
// Python's .lstrip('\n') / .rstrip('\n') as used by the Qwen3.5 template.
function StripNewlines(const S: string; Lead: boolean): string;
var
  First, Last: integer;
begin
  First := 1;
  Last := Length(S);
  if Lead then
    while (First <= Last) and (S[First] = #10) do Inc(First)
  else
    while (Last >= First) and (S[Last] = #10) do Dec(Last);
  Result := Copy(S, First, Last - First + 1);
end;

// The Qwen3.5/3.6 template's reasoning split, applied to an assistant
// content that was already |trim'ed:
//   reasoning = content.split('</think>')[0].rstrip('\n')
//                      .split('<think>')[-1].lstrip('\n')  |trim
//   content   = content.split('</think>')[-1].lstrip('\n')
// No-op (Reasoning='') when the content has no '</think>'.
procedure SplitQwenThink(var Content: string; out Reasoning: string);
var
  FirstClose, LastClose, LastOpen: integer;
  Before: string;
begin
  Reasoning := '';
  FirstClose := Pos('</think>', Content);
  if FirstClose = 0 then exit;
  Before := StripNewlines(Copy(Content, 1, FirstClose - 1), {Lead=}false);
  LastOpen := RPos('<think>', Before);
  if LastOpen > 0 then
    Before := Copy(Before, LastOpen + Length('<think>'), MaxInt);
  Reasoning := PyStrip(StripNewlines(Before, {Lead=}true));
  LastClose := RPos('</think>', Content);
  Content := StripNewlines(
    Copy(Content, LastClose + Length('</think>'), MaxInt), {Lead=}true);
end;

// Shared ChatML body used by cfChatML, cfQwen, cfQwen3_5 and cfQwen3_8 (see
// TChatMLCoreOptions). Records assistant-content spans into Spans (1-based
// offsets into Result) for return_assistant_tokens_mask, and the content of
// every message into ContentSpans.
function RenderChatMLCore(const Messages: array of TChatMessage;
  AddGenerationPrompt: boolean; const Opts: TChatMLCoreOptions;
  var Spans, ContentSpans: TChatSpanArray): string;
var
  Cnt, ContentStart, FirstMessage, MessagesHi, LastQueryIdx: integer;
  OutLen, PreSize, Idx: integer;
  Content, Leading, Reasoning: string;

  // Appends to Result through a write index over a geometrically grown
  // buffer, so a conversation of N turns costs O(total length) instead of a
  // reallocation and a full copy per fragment (#23). Result is truncated to
  // OutLen once, at the end.
  procedure Append(const S: string);
  var
    AppendLen, Capacity: integer;
  begin
    AppendLen := Length(S);
    if AppendLen = 0 then Exit;
    Capacity := Length(Result);
    if OutLen + AppendLen > Capacity then
    begin
      Capacity := Capacity * 2;
      if Capacity < OutLen + AppendLen then Capacity := OutLen + AppendLen;
      SetLength(Result, Capacity);
    end;
    Move(S[1], Result[OutLen + 1], AppendLen);
    Inc(OutLen, AppendLen);
  end;

  procedure AppendMessageText(const S: string);
  begin
    AddSpan(ContentSpans, OutLen + 1, Length(S));
    Append(S);
  end;

  // Single-character form: avoids the char-to-string temporary Append would
  // need for the newlines that separate every ChatML field.
  procedure AppendCh(C: char);
  var
    Capacity: integer;
  begin
    Capacity := Length(Result);
    if OutLen + 1 > Capacity then
    begin
      Capacity := Capacity * 2;
      if Capacity < OutLen + 1 then Capacity := OutLen + 1;
      SetLength(Result, Capacity);
    end;
    Inc(OutLen);
    Result[OutLen] := C;
  end;

begin
  Result := '';
  OutLen := 0;
  SetLength(Spans, 0);
  MessagesHi := High(Messages);
  // Every turn contributes its role and content plus a fixed frame; presize to
  // that so the common case never grows the buffer at all.
  PreSize := 256;
  for Idx := 0 to MessagesHi do
    PreSize := PreSize + Length(Messages[Idx].Role) +
      Length(Messages[Idx].Content) + 48;
  SetLength(Result, PreSize);
  if Opts.InjectQwenDefaultSystem and
    not ((Length(Messages) > 0) and (Messages[0].Role = 'system')) then
  begin
    Append('<|im_start|>system');
    AppendCh(#10);
    Append(csQwenDefaultSystem);
    Append('<|im_end|>');
    AppendCh(#10);
  end;
  FirstMessage := 0;
  // Qwen3.8: the leading system message is consumed here, led by the
  // reasoning-effort instruction; an empty one leaves the instruction
  // standing alone as the system turn.
  if Opts.ReasoningSystemHeader then
  begin
    Content := '';
    if (Length(Messages) > 0) and (Messages[0].Role = 'system') then
    begin
      Content := PyStrip(Messages[0].Content);
      FirstMessage := 1;
    end;
    if (Content <> '') and (Opts.ReasoningInstructions <> '') then
      Content := Opts.ReasoningInstructions + #10#10 + Content
    else if Content = '' then
      Content := Opts.ReasoningInstructions;
    if Content <> '' then
    begin
      Append('<|im_start|>system');
      AppendCh(#10);
      AppendMessageText(Content);
      Append('<|im_end|>');
      AppendCh(#10);
    end;
  end;
  // Qwen3.5/3.6: index of the last real user query -- the last user turn
  // whose trimmed content is not a <tool_response>...</tool_response>
  // wrapper (the template's ns.last_query_index backward scan). Assistant
  // turns AFTER it keep their reasoning; earlier ones are stripped.
  LastQueryIdx := MessagesHi;
  if Opts.ThinkStyle = tsSplitBeforeLastQuery then
    for Cnt := MessagesHi downto 0 do
      if Messages[Cnt].Role = 'user' then
      begin
        Content := PyStrip(LeadingText(Messages[Cnt]) + Messages[Cnt].Content);
        if not (AnsiStartsStr('<tool_response>', Content) and
          AnsiEndsStr('</tool_response>', Content)) then
        begin
          LastQueryIdx := Cnt;
          break;
        end;
      end;
  for Cnt := FirstMessage to MessagesHi do
  begin
    Leading := LeadingText(Messages[Cnt]);
    Content := Leading + Messages[Cnt].Content;
    if Opts.TrimContents then Content := PyStrip(Content);
    Delete(Content, 1, Length(Leading));
    Append('<|im_start|>');
    Append(Messages[Cnt].Role);
    AppendCh(#10);
    if Messages[Cnt].Role = 'assistant' then
      case Opts.ThinkStyle of
        tsSplitBeforeLastQuery:
          begin
            SplitQwenThink(Content, Reasoning);
            if Cnt > LastQueryIdx then
            begin
              Append('<think>');
              AppendCh(#10);
              AppendMessageText(Reasoning);
              AppendCh(#10);
              Append('</think>');
              Append(#10#10);
            end;
          end;
        tsEmptyFrameAlways:
          begin
            Append('<think>');
            Append(#10#10);
            Append('</think>');
            Append(#10#10);
          end;
      end;
    Append(Leading);
    ContentStart := OutLen + 1;
    AppendMessageText(Content);
    if Messages[Cnt].Role = 'assistant' then
      AddSpan(Spans, ContentStart, Length(Content));
    Append('<|im_end|>');
    AppendCh(#10);
  end;
  if AddGenerationPrompt then
  begin
    Append('<|im_start|>assistant');
    AppendCh(#10);
    Append(Opts.GenPromptSuffix);
  end;
  SetLength(Result, OutLen);
end;

function RenderLlama2(const Messages: array of TChatMessage;
  var ContentSpans: TChatSpanArray): string;
const
  csSystemOpen = '<<SYS>>' + #10;
  csSystemClose = #10 + '<</SYS>>' + #10#10;
var
  Cnt, LoopFirst, LoopIdx, MessagesHi, SystemMarkupLen: integer;
  SystemMessage, Leading, Content: string;
  HasSystem: boolean;
begin
  Result := '';
  HasSystem := (Length(Messages) > 0) and (Messages[0].Role = 'system');
  if HasSystem then
  begin
    SystemMessage := Messages[0].Content;
    LoopFirst := 1;
  end
  else
    LoopFirst := 0;
  MessagesHi := High(Messages);
  for Cnt := LoopFirst to MessagesHi do
  begin
    LoopIdx := Cnt - LoopFirst;
    // {% if (role == 'user') != (loop.index0 % 2 == 0) %}raise{% endif %}
    if (Messages[Cnt].Role = 'user') <> (LoopIdx mod 2 = 0) then
      raise ENeuralChatError.Create(csAlternateError);
    if (LoopIdx = 0) and HasSystem then
    begin
      // The template strips the whole turn, so a blank message also loses the
      // line ends of the markup before it.
      Leading := LeadingText(Messages[Cnt]);
      Content := PyStrip(csSystemOpen + SystemMessage + csSystemClose +
        Leading + Messages[Cnt].Content);
      SystemMarkupLen := Length(csSystemOpen) + Length(SystemMessage) +
        Length(csSystemClose) + Length(Leading);
      Result := Result + '<s>[INST] ' + csSystemOpen;
      AppendContent(Result, SystemMessage, ContentSpans);
      Result := Result + Copy(Content, Length(csSystemOpen) +
        Length(SystemMessage) + 1, Length(csSystemClose) + Length(Leading));
      AppendContent(Result, Copy(Content, SystemMarkupLen + 1, MaxInt),
        ContentSpans);
      Result := Result + ' [/INST]';
      continue;
    end;
    Content := PyStrip(Messages[Cnt].Content);
    if Messages[Cnt].Role = 'user' then
    begin
      Result := Result + '<s>[INST] ';
      AppendMessage(Result, Messages[Cnt], {IsStripped=}true, ContentSpans);
      Result := Result + ' [/INST]';
    end
    else if Messages[Cnt].Role = 'assistant' then
    begin
      Result := Result + ' ';
      AppendContent(Result, Content, ContentSpans);
      Result := Result + ' </s>';
    end;
    // other roles: the template has no branch for them -> emit nothing
  end;
  // add_generation_prompt is a no-op: the trailing [/INST] cues the model
end;

function RenderLlama3(const Messages: array of TChatMessage;
  AddGenerationPrompt: boolean; var ContentSpans: TChatSpanArray): string;
var
  Cnt, MessagesHi: integer;
begin
  Result := '';
  MessagesHi := High(Messages);
  for Cnt := 0 to MessagesHi do
  begin
    if Cnt = 0 then Result := Result + '<|begin_of_text|>';
    Result := Result + '<|start_header_id|>' + Messages[Cnt].Role +
      '<|end_header_id|>' + #10#10;
    AppendMessage(Result, Messages[Cnt], {IsStripped=}true, ContentSpans);
    Result := Result + '<|eot_id|>';
  end;
  if AddGenerationPrompt then
    Result := Result + '<|start_header_id|>assistant<|end_header_id|>' +
      #10#10;
end;

function RenderZephyr(const Messages: array of TChatMessage;
  AddGenerationPrompt: boolean; var ContentSpans: TChatSpanArray): string;
var
  Cnt, MessagesHi: integer;
  Role: string;
begin
  Result := '';
  MessagesHi := High(Messages);
  for Cnt := 0 to MessagesHi do
  begin
    Role := Messages[Cnt].Role;
    if (Role = 'user') or (Role = 'system') or (Role = 'assistant') then
    begin
      Result := Result + '<|' + Role + '|>' + #10;
      AppendMessage(Result, Messages[Cnt], {IsStripped=}false, ContentSpans);
      Result := Result + '</s>' + #10;
    end;
    // {% if loop.last and add_generation_prompt %} -- INSIDE the loop, so
    // an empty conversation gets no generation prompt (HF parity).
    if (Cnt = MessagesHi) and AddGenerationPrompt then
      Result := Result + '<|assistant|>' + #10;
  end;
end;

function RenderGemma(const Messages: array of TChatMessage;
  AddGenerationPrompt: boolean; var ContentSpans: TChatSpanArray): string;
var
  Cnt, MessagesHi: integer;
  Role: string;
begin
  Result := '<bos>';
  if (Length(Messages) > 0) and (Messages[0].Role = 'system') then
    raise ENeuralChatError.Create('System role not supported');
  MessagesHi := High(Messages);
  for Cnt := 0 to MessagesHi do
  begin
    if (Messages[Cnt].Role = 'user') <> (Cnt mod 2 = 0) then
      raise ENeuralChatError.Create(csAlternateError);
    if Messages[Cnt].Role = 'assistant' then
      Role := 'model'
    else
      Role := Messages[Cnt].Role;
    Result := Result + '<start_of_turn>' + Role + #10;
    AppendMessage(Result, Messages[Cnt], {IsStripped=}true, ContentSpans);
    Result := Result + '<end_of_turn>' + #10;
  end;
  if AddGenerationPrompt then
    Result := Result + '<start_of_turn>model' + #10;
end;

// strip_thinking of the Gemma 4 template: every '<|channel>...<channel|>'
// block is cut, then the remainder is trimmed.
function Gemma4StripThinking(const Text: string): string;
var
  Rest, Part: string;
  CloseAt, OpenAt: integer;
begin
  Result := '';
  Rest := Text;
  repeat
    CloseAt := Pos(csGemma4ThinkingEnd, Rest);
    if CloseAt > 0 then
    begin
      Part := Copy(Rest, 1, CloseAt - 1);
      Delete(Rest, 1, CloseAt - 1 + Length(csGemma4ThinkingEnd));
    end
    else
    begin
      Part := Rest;
      Rest := '';
    end;
    OpenAt := Pos(csGemma4ThinkingStart, Part);
    if OpenAt > 0 then Part := Copy(Part, 1, OpenAt - 1);
    Result := Result + Part;
  until CloseAt = 0;
  Result := PyStrip(Result);
end;

// Gemma 4 chat template (google/gemma-4-*-it, google/medgemma-2-*-it) for
// plain system/user/assistant conversations: no tools, string contents.
// Thinking is the template's enable_thinking: '<|think|>' opens the system
// turn, which then exists even without a system message; the model answers
// with a '<|channel>thought ... <channel|>' block before its reply, and that
// block is cut from model history (Gemma4StripThinking) either way.
function RenderGemma4(const Messages: array of TChatMessage;
  AddGenerationPrompt, Thinking: boolean;
  var ContentSpans: TChatSpanArray): string;
var
  Cnt, First, MessagesHi: integer;
  Role, PrevRole: string;
  HasSystem: boolean;
begin
  Result := '<bos>';
  First := 0;
  HasSystem := (Length(Messages) > 0) and ((Messages[0].Role = 'system') or
    (Messages[0].Role = 'developer'));
  if HasSystem or Thinking then
  begin
    Result := Result + '<|turn>system' + #10;
    if Thinking then Result := Result + '<|think|>' + #10;
    if HasSystem then
    begin
      AppendContent(Result, PyStrip(Messages[0].Content), ContentSpans);
      First := 1;
    end;
    Result := Result + '<turn|>' + #10;
  end;
  MessagesHi := High(Messages);
  PrevRole := '';
  for Cnt := First to MessagesHi do
  begin
    if Messages[Cnt].Role = 'assistant' then Role := 'model'
    else Role := Messages[Cnt].Role;
    // A model message right after an assistant one continues its turn.
    if not ((Role = 'model') and (PrevRole = 'assistant')) then
      Result := Result + '<|turn>' + Role + #10;
    if Role = 'model' then
      AppendContent(Result, Gemma4StripThinking(Messages[Cnt].Content),
        ContentSpans)
    else
      AppendMessage(Result, Messages[Cnt], {IsStripped=}true, ContentSpans);
    // ... and the earlier one leaves its turn open for it.
    if not ((Role = 'model') and (Cnt < MessagesHi) and
       (Messages[Cnt + 1].Role = 'assistant')) then
      Result := Result + '<turn|>' + #10;
    PrevRole := Messages[Cnt].Role;
  end;
  if AddGenerationPrompt then
    Result := Result + '<|turn>model' + #10;
end;

function RenderPhi3(const Messages: array of TChatMessage;
  AddGenerationPrompt: boolean; var ContentSpans: TChatSpanArray): string;
var
  Cnt, MessagesHi: integer;
  Role: string;
begin
  Result := '';
  MessagesHi := High(Messages);
  for Cnt := 0 to MessagesHi do
  begin
    Role := Messages[Cnt].Role;
    if (Role = 'system') or (Role = 'user') or (Role = 'assistant') then
    begin
      Result := Result + '<|' + Role + '|>' + #10;
      AppendMessage(Result, Messages[Cnt], {IsStripped=}false, ContentSpans);
      Result := Result + '<|end|>' + #10;
    end;
  end;
  if AddGenerationPrompt then
    Result := Result + '<|assistant|>' + #10
  else
    Result := Result + '<|endoftext|>'; // {% else %}{{ eos_token }}
end;

function RenderMistral(const Messages: array of TChatMessage;
  var ContentSpans: TChatSpanArray): string;
var
  Cnt, MessagesHi: integer;
begin
  Result := '<s>';
  MessagesHi := High(Messages);
  for Cnt := 0 to MessagesHi do
  begin
    if (Messages[Cnt].Role = 'user') <> (Cnt mod 2 = 0) then
      raise ENeuralChatError.Create(csAlternateError);
    if Messages[Cnt].Role = 'user' then
    begin
      Result := Result + '[INST] ';
      AppendMessage(Result, Messages[Cnt], {IsStripped=}false, ContentSpans);
      Result := Result + ' [/INST]';
    end
    else if Messages[Cnt].Role = 'assistant' then
    begin
      AppendContent(Result, Messages[Cnt].Content, ContentSpans);
      Result := Result + '</s> ';
    end
    else
      raise ENeuralChatError.Create(
        'Only user and assistant roles are supported!');
  end;
end;

function RenderDeepSeek(const Messages: array of TChatMessage;
  AddGenerationPrompt: boolean; var ContentSpans: TChatSpanArray): string;
var
  Cnt, MessagesHi: integer;
  Role: string;
begin
  // {{ bos_token }} -- always emitted, exactly once, before the loop.
  Result := csDeepSeekBos;
  MessagesHi := High(Messages);
  for Cnt := 0 to MessagesHi do
  begin
    Role := Messages[Cnt].Role;
    if Role = 'user' then Result := Result + 'User: '
    else if Role = 'assistant' then Result := Result + 'Assistant: '
    else if Role <> 'system' then continue;
    AppendMessage(Result, Messages[Cnt], {IsStripped=}false, ContentSpans);
    if Role = 'assistant' then Result := Result + csDeepSeekEos
    else Result := Result + #10#10;
    // other roles: the template has no branch for them -> emit nothing.
    // NOTE: no content strip and no role-alternation check (HF parity).
  end;
  if AddGenerationPrompt then
    Result := Result + 'Assistant:';
end;

function DeepSeekEndOfSentence(): string;
begin
  Result := csDeepSeekEos;
end;

function RenderPhi4Mini(const Messages: array of TChatMessage;
  AddGenerationPrompt: boolean; var ContentSpans: TChatSpanArray): string;
var
  Cnt, MessagesHi: integer;
  Role: string;
begin
  // Like cfPhi3 but the <|...|> tags carry NO trailing newline, and there
  // is no eos fallback when add_generation_prompt is false.
  Result := '';
  MessagesHi := High(Messages);
  for Cnt := 0 to MessagesHi do
  begin
    Role := Messages[Cnt].Role;
    if (Role = 'system') or (Role = 'user') or (Role = 'assistant') then
    begin
      Result := Result + '<|' + Role + '|>';
      AppendMessage(Result, Messages[Cnt], {IsStripped=}false, ContentSpans);
      Result := Result + '<|end|>';
    end;
  end;
  if AddGenerationPrompt then
    Result := Result + '<|assistant|>';
end;

// LLaVA-1.5 vicuna-style multimodal template. A system preamble (the supplied
// system turn, else the default) then alternating "USER: <content>" /
// " ASSISTANT: <content></s>" turns, space-separated (the llava_v1
// conv_template: sep ' ', sep2 '</s>'). The user content carries the
// "<image>\n" placeholder verbatim; EncodeChat / the LLaVA demo expand it to
// the projected visual tokens. Coded by Claude (AI).
function RenderLlava(const Messages: array of TChatMessage;
  AddGenerationPrompt: boolean; var ContentSpans: TChatSpanArray): string;
var
  Cnt, MessagesHi: integer;
  Role, SystemMsg: string;
  HaveSystem: boolean;
begin
  // Leading system preamble: the supplied system turn, or the default.
  HaveSystem := (Length(Messages) > 0) and (Messages[0].Role = 'system');
  if HaveSystem then SystemMsg := Messages[0].Content
  else SystemMsg := csLlavaDefaultSystem;
  Result := '';
  AppendContent(Result, SystemMsg, ContentSpans);
  MessagesHi := High(Messages);
  for Cnt := 0 to MessagesHi do
  begin
    Role := Messages[Cnt].Role;
    if Role = 'system' then continue;  // already emitted as the preamble
    if Role = 'user' then Result := Result + ' USER: '
    else if Role = 'assistant' then Result := Result + ' ASSISTANT: '
    else continue;
    AppendMessage(Result, Messages[Cnt], {IsStripped=}false, ContentSpans);
    if Role = 'assistant' then Result := Result + '</s>';
  end;
  if AddGenerationPrompt then
    Result := Result + ' ASSISTANT:';
end;

// ===================================================================
// Mini-Jinja subset interpreter (chat templates v2).
// ===================================================================
//
// Pipeline: Tokenize (split into TEXT / {{...}} / {%...%} chunks honouring
// {%- -%} and trim_blocks+lstrip_blocks) -> recursive descent over the
// chunk stream evaluating expressions against a dynamic scope. There is no
// separate AST: control blocks are executed by scanning the matching
// end tag, because the template language is tiny and linear.

type
  // A dynamic value. Lists/objects are modelled lazily: a value points back
  // into the host Messages array by index range rather than copying.
  TJValueKind = (jvUndefined, jvString, jvInt, jvBool, jvMessages,
    jvMessage, jvLoop);
  TJValue = record
    Kind: TJValueKind;
    Str: string;
    IntV: integer;
    BoolV: boolean;
    // jvMessages: a (possibly sliced) window over the host messages.
    SliceLo, SliceHi: integer;   // inclusive..exclusive host indices
    // jvMessage: index into the host messages array.
    MsgIdx: integer;
    // jvLoop: the loop bookkeeping (index0 within the iterated slice).
    LoopIndex0, LoopCount: integer;
  end;

  TJVarBinding = record
    Name: string;
    Value: TJValue;
  end;

  // The interpreter object. One instance per RenderChatTemplate call.
  TJInterp = class
  private
    FTemplate: string;
    FMessages: array of TChatMessage;
    FAddGen: boolean;
    FBos, FEos: string;
    FVars: array of TJVarBinding;
    FOutput: string;
    // characters of FOutput actually written; FOutput itself is a buffer that
    // grows geometrically and is truncated once, in Render.
    FOutLen: integer;
    // chunk stream
    FChunks: array of record
      Kind: char;   // 'T' text, 'O' output {{ }}, 'S' statement {% %}
      Text: string; // payload (for 'O'/'S' the inner expression, trimmed)
      // 'S' chunks only: Text split into its leading keyword and the
      // remainder. Every block walk (FindMatchingEnd, ExecIf, ExecRange)
      // needs this split, and a nested loop re-walks the same chunks once
      // per iteration, so it is computed once at tokenize time (#27).
      Kw, Rest: string;
    end;
    procedure Tokenize;
    procedure Fail(const Msg: string);
    function LookupVar(const Name: string; out V: TJValue): boolean;
    procedure SetVar(const Name: string; const V: TJValue);
    function MakeStr(const S: string): TJValue;
    function MakeInt(I: integer): TJValue;
    function MakeBool(B: boolean): TJValue;
    function MakeUndefined: TJValue;
    function ToStr(const V: TJValue): string;
    function Truthy(const V: TJValue): boolean;
    function ValuesEqual(const A, B: TJValue): boolean;
    // expression parser (operates on a single statement/output string)
    function ParseExpr(const S: string; var P: integer): TJValue;
    function ParseOr(const S: string; var P: integer): TJValue;
    function ParseAnd(const S: string; var P: integer): TJValue;
    function ParseNot(const S: string; var P: integer): TJValue;
    function ParseCompare(const S: string; var P: integer): TJValue;
    function ParseConcat(const S: string; var P: integer): TJValue;
    function ParseAddSub(const S: string; var P: integer): TJValue;
    function ParseMulMod(const S: string; var P: integer): TJValue;
    function ParsePostfix(const S: string; var P: integer): TJValue;
    function ParsePrimary(const S: string; var P: integer): TJValue;
    procedure SkipWs(const S: string; var P: integer);
    function PeekWord(const S: string; P: integer; const W: string): boolean;
    procedure Emit(const S: string);
    // block execution: render chunk range [Lo..Hi) into FOutput
    procedure ExecRange(Lo, Hi: integer);
    procedure ExecIf(Lo, EndIdx: integer; const FirstCond: string);
    function EvalFullExpr(const S: string): TJValue;
    function FindMatchingEnd(Lo: integer;
      const OpenKw, EndKw: string): integer;
  public
    constructor Create(const ATemplate: string;
      const AMessages: array of TChatMessage; AAddGen: boolean;
      const ABos, AEos: string);
    function Render: string;
  end;

constructor TJInterp.Create(const ATemplate: string;
  const AMessages: array of TChatMessage; AAddGen: boolean;
  const ABos, AEos: string);
var
  I, AMessagesHi: integer;
begin
  inherited Create;
  FTemplate := ATemplate;
  SetLength(FMessages, Length(AMessages));
  AMessagesHi := High(AMessages);
  for I := 0 to AMessagesHi do
    FMessages[I] := ChatMessage(AMessages[I].Role,
      LeadingText(AMessages[I]) + AMessages[I].Content);
  FAddGen := AAddGen;
  FBos := ABos;
  FEos := AEos;
end;

procedure TJInterp.Fail(const Msg: string);
begin
  raise EChatTemplateError.Create('chat_template: ' + Msg);
end;

function TJInterp.MakeStr(const S: string): TJValue;
begin
  FillChar(Result, SizeOf(Result), 0);
  Result.Kind := jvString;
  Result.Str := S;
end;

function TJInterp.MakeInt(I: integer): TJValue;
begin
  FillChar(Result, SizeOf(Result), 0);
  Result.Kind := jvInt;
  Result.IntV := I;
end;

function TJInterp.MakeBool(B: boolean): TJValue;
begin
  FillChar(Result, SizeOf(Result), 0);
  Result.Kind := jvBool;
  Result.BoolV := B;
end;

function TJInterp.MakeUndefined: TJValue;
begin
  FillChar(Result, SizeOf(Result), 0);
  Result.Kind := jvUndefined;
end;

function TJInterp.ToStr(const V: TJValue): string;
begin
  case V.Kind of
    jvString: Result := V.Str;
    jvInt: Result := IntToStr(V.IntV);
    jvBool: if V.BoolV then Result := 'True' else Result := 'False';
    jvUndefined: Result := '';
    else
      Fail('cannot stringify a list/object value');
  end;
end;

function TJInterp.Truthy(const V: TJValue): boolean;
begin
  case V.Kind of
    jvUndefined: Result := false;
    jvBool: Result := V.BoolV;
    jvString: Result := V.Str <> '';
    jvInt: Result := V.IntV <> 0;
    jvMessages: Result := (V.SliceHi - V.SliceLo) > 0;
    jvMessage: Result := true;
    else Result := true;
  end;
end;

function TJInterp.ValuesEqual(const A, B: TJValue): boolean;
begin
  // bool vs bool, int vs int, string vs string; undefined never equals a
  // concrete value except undefined==undefined.
  if (A.Kind = jvUndefined) or (B.Kind = jvUndefined) then
    Result := (A.Kind = jvUndefined) and (B.Kind = jvUndefined)
  else if (A.Kind = jvBool) or (B.Kind = jvBool) then
    Result := (A.Kind = jvBool) and (B.Kind = jvBool) and (A.BoolV = B.BoolV)
  else if (A.Kind = jvInt) and (B.Kind = jvInt) then
    Result := A.IntV = B.IntV
  else if (A.Kind = jvString) and (B.Kind = jvString) then
    Result := A.Str = B.Str
  else
    Result := false;
end;

function TJInterp.LookupVar(const Name: string; out V: TJValue): boolean;
var
  I: integer;
begin
  // user-set variables take precedence (a {% set %} can shadow specials).
  for I := High(FVars) downto 0 do
    if FVars[I].Name = Name then
    begin
      V := FVars[I].Value;
      Exit(true);
    end;
  if Name = 'messages' then
  begin
    FillChar(V, SizeOf(V), 0);
    V.Kind := jvMessages;
    V.SliceLo := 0;
    V.SliceHi := Length(FMessages);
    Exit(true);
  end
  else if Name = 'add_generation_prompt' then
  begin
    V := MakeBool(FAddGen);
    Exit(true);
  end
  else if Name = 'bos_token' then begin V := MakeStr(FBos); Exit(true); end
  else if Name = 'eos_token' then begin V := MakeStr(FEos); Exit(true); end
  else if Name = 'true' then begin V := MakeBool(true); Exit(true); end
  else if Name = 'false' then begin V := MakeBool(false); Exit(true); end
  else if Name = 'none' then begin V := MakeUndefined; Exit(true); end;
  V := MakeUndefined;
  Result := false;
end;

procedure TJInterp.SetVar(const Name: string; const V: TJValue);
var
  I, FVarsHi: integer;
begin
  FVarsHi := High(FVars);
  for I := 0 to FVarsHi do
    if FVars[I].Name = Name then
    begin
      FVars[I].Value := V;
      Exit;
    end;
  SetLength(FVars, Length(FVars) + 1);
  FVars[High(FVars)].Name := Name;
  FVars[High(FVars)].Value := V;
end;

// --- Tokenizer: split FTemplate into TEXT / output / statement chunks,
// applying whitespace control. trim_blocks: a block tag {% %} that is
// immediately followed by a newline swallows that newline. lstrip_blocks:
// whitespace from line start up to a block tag is stripped. {%- strips all
// whitespace before; -%} strips all whitespace after (overrides the block
// defaults). Same for {{- -}}.
// Splits a statement chunk into its leading keyword and the remainder.
procedure StatementKeyword(const Body: string;
  out Kw, Rest: string); forward;

procedure TJInterp.Tokenize;
var
  P, Len, TagStart, TagEnd, ChunkCount: integer;
  T: string;
  IsStmt, TrimLeft, TrimRight: boolean;
  Inner, PrevText: string;
  K: integer;

  procedure AddChunk(Kind: char; const Txt: string);
  begin
    if ChunkCount = Length(FChunks) then
    begin
      // geometric growth: a template is thousands of chunks long and the
      // stream is appended one chunk at a time (#23).
      if ChunkCount = 0 then SetLength(FChunks, 16)
      else SetLength(FChunks, ChunkCount * 2);
    end;
    FChunks[ChunkCount].Kind := Kind;
    FChunks[ChunkCount].Text := Txt;
    if Kind = 'S'
    then StatementKeyword(Txt, FChunks[ChunkCount].Kw,
      FChunks[ChunkCount].Rest)
    else
    begin
      FChunks[ChunkCount].Kw := '';
      FChunks[ChunkCount].Rest := '';
    end;
    Inc(ChunkCount);
  end;

begin
  T := FTemplate;
  Len := Length(T);
  ChunkCount := 0;
  P := 1;
  while P <= Len do
  begin
    // find next tag opener "{{" or "{%"
    TagStart := 0;
    K := P;
    while K < Len do
    begin
      if (T[K] = '{') and ((T[K + 1] = '{') or (T[K + 1] = '%')) then
      begin
        TagStart := K;
        Break;
      end;
      Inc(K);
    end;
    if TagStart = 0 then
    begin
      // trailing text
      if P <= Len then AddChunk('T', Copy(T, P, Len - P + 1));
      Break;
    end;
    // emit preceding text chunk
    if TagStart > P then AddChunk('T', Copy(T, P, TagStart - P));
    IsStmt := T[TagStart + 1] = '%';
    // detect left trim marker "{{-" / "{%-"
    TrimLeft := (TagStart + 2 <= Len) and (T[TagStart + 2] = '-');
    // find tag end
    TagEnd := 0;
    K := TagStart + 2;
    while K < Len do
    begin
      if IsStmt and (T[K] = '%') and (T[K + 1] = '}') then
      begin TagEnd := K; Break; end;
      if (not IsStmt) and (T[K] = '}') and (T[K + 1] = '}') then
      begin TagEnd := K; Break; end;
      Inc(K);
    end;
    if TagEnd = 0 then Fail('unterminated tag');
    TrimRight := (T[TagEnd - 1] = '-');
    Inner := Copy(T, TagStart + 2, TagEnd - (TagStart + 2));
    if TrimLeft then Delete(Inner, 1, 1);
    if TrimRight then Delete(Inner, Length(Inner), 1);
    Inner := Trim(Inner);

    // apply left-side whitespace control to the previously emitted TEXT.
    if ChunkCount > 0 then
    begin
      if FChunks[ChunkCount - 1].Kind = 'T' then
      begin
        PrevText := FChunks[ChunkCount - 1].Text;
        if TrimLeft then
        begin
          // strip ALL trailing whitespace: scan back to the cut and truncate
          // once, instead of one Delete (and one string move) per character.
          K := Length(PrevText);
          while (K > 0) and (PrevText[K] in [' ', #9, #10, #13]) do Dec(K);
          SetLength(PrevText, K);
        end
        else if IsStmt then
        begin
          // lstrip_blocks: strip spaces/tabs back to the last newline.
          K := Length(PrevText);
          while (K > 0) and (PrevText[K] in [' ', #9]) do Dec(K);
          if (K = 0) or (PrevText[K] = #10) then
            SetLength(PrevText, K);
        end;
        FChunks[ChunkCount - 1].Text := PrevText;
      end;
    end;

    if IsStmt then AddChunk('S', Inner) else AddChunk('O', Inner);

    P := TagEnd + 2;
    // right-side whitespace control on the text that FOLLOWS.
    if TrimRight then
    begin
      while (P <= Len) and (T[P] in [' ', #9, #10, #13]) do Inc(P);
    end
    else if IsStmt then
    begin
      // trim_blocks: swallow a single trailing newline (and a preceding CR).
      if (P <= Len) and (T[P] = #13) and (P + 1 <= Len) and (T[P + 1] = #10)
        then Inc(P, 2)
      else if (P <= Len) and (T[P] = #10) then Inc(P);
    end;
  end;
  SetLength(FChunks, ChunkCount);
end;

procedure TJInterp.SkipWs(const S: string; var P: integer);
begin
  while (P <= Length(S)) and (S[P] in [' ', #9, #10, #13]) do Inc(P);
end;

function TJInterp.PeekWord(const S: string; P: integer;
  const W: string): boolean;
var
  I, E, WordLen, SrcLen: integer;
begin
  // matches keyword W at P followed by a non-identifier char (word boundary).
  // Compared in place: a probe that fails on its first character must not cost
  // the allocation of a Copy (#23).
  WordLen := Length(W);
  SrcLen := Length(S);
  E := P + WordLen;
  if (P < 1) or (E - 1 > SrcLen) then Exit(false);
  for I := 1 to WordLen do
    if S[P + I - 1] <> W[I] then Exit(false);
  Result := (E > SrcLen) or not (S[E] in
    ['a'..'z', 'A'..'Z', '0'..'9', '_']);
end;

// --- expression evaluation (recursive descent) ---

function TJInterp.ParseExpr(const S: string; var P: integer): TJValue;
begin
  Result := ParseOr(S, P);
end;

function TJInterp.ParseOr(const S: string; var P: integer): TJValue;
var
  R: TJValue;
begin
  Result := ParseAnd(S, P);
  SkipWs(S, P);
  while PeekWord(S, P, 'or') do
  begin
    Inc(P, 2);
    R := ParseAnd(S, P);
    Result := MakeBool(Truthy(Result) or Truthy(R));
    SkipWs(S, P);
  end;
end;

function TJInterp.ParseAnd(const S: string; var P: integer): TJValue;
var
  R: TJValue;
begin
  Result := ParseNot(S, P);
  SkipWs(S, P);
  while PeekWord(S, P, 'and') do
  begin
    Inc(P, 3);
    R := ParseNot(S, P);
    Result := MakeBool(Truthy(Result) and Truthy(R));
    SkipWs(S, P);
  end;
end;

function TJInterp.ParseNot(const S: string; var P: integer): TJValue;
var
  R: TJValue;
begin
  SkipWs(S, P);
  if PeekWord(S, P, 'not') then
  begin
    Inc(P, 3);
    R := ParseNot(S, P);
    Result := MakeBool(not Truthy(R));
  end
  else
    Result := ParseCompare(S, P);
end;

function TJInterp.ParseCompare(const S: string; var P: integer): TJValue;
var
  R: TJValue;
  Op: string;
  Cmp: integer;
  Res: boolean;
begin
  Result := ParseConcat(S, P);
  SkipWs(S, P);
  // 'is defined' / 'is not defined'
  if PeekWord(S, P, 'is') then
  begin
    Inc(P, 2);
    SkipWs(S, P);
    if PeekWord(S, P, 'not') then
    begin
      Inc(P, 3); SkipWs(S, P);
      if not PeekWord(S, P, 'defined') then Fail('expected ''defined''');
      Inc(P, 7);
      Result := MakeBool(Result.Kind = jvUndefined);
    end
    else if PeekWord(S, P, 'defined') then
    begin
      Inc(P, 7);
      Result := MakeBool(Result.Kind <> jvUndefined);
    end
    else
      Fail('unsupported ''is'' test');
    Exit;
  end;
  // relational / equality operators
  // Two direct character tests per operator instead of four Copy allocations
  // (#23); the two-character forms are checked first so '<=' still wins
  // over '<'.
  Op := '';
  if P <= Length(S) then
  begin
    if P < Length(S) then
    begin
      if S[P + 1] = '=' then
        case S[P] of
          '=': Op := '==';
          '!': Op := '!=';
          '<': Op := '<=';
          '>': Op := '>=';
        end;
    end;
    if Op = '' then
      case S[P] of
        '<': Op := '<';
        '>': Op := '>';
      end;
  end;
  if Op = '' then Exit;
  Inc(P, Length(Op));
  R := ParseConcat(S, P);
  case Op of
    '==': Result := MakeBool(ValuesEqual(Result, R));
    '!=': Result := MakeBool(not ValuesEqual(Result, R));
    else
    begin
      if (Result.Kind <> jvInt) or (R.Kind <> jvInt) then
        Fail('relational comparison needs integers');
      if Result.IntV < R.IntV then Cmp := -1
      else if Result.IntV > R.IntV then Cmp := 1
      else Cmp := 0;
      case Op of
        '<': Res := Cmp < 0;
        '<=': Res := Cmp <= 0;
        '>': Res := Cmp > 0;
        '>=': Res := Cmp >= 0;
        else Res := false;
      end;
      Result := MakeBool(Res);
    end;
  end;
end;

function TJInterp.ParseConcat(const S: string; var P: integer): TJValue;
var
  R: TJValue;
begin
  Result := ParseAddSub(S, P);
  SkipWs(S, P);
  while (P <= Length(S)) and (S[P] = '~') do
  begin
    Inc(P);
    R := ParseAddSub(S, P);
    Result := MakeStr(ToStr(Result) + ToStr(R));
    SkipWs(S, P);
  end;
end;

function TJInterp.ParseAddSub(const S: string; var P: integer): TJValue;
var
  R: TJValue;
  Op: char;
begin
  Result := ParseMulMod(S, P);
  SkipWs(S, P);
  while (P <= Length(S)) and ((S[P] = '+') or (S[P] = '-')) do
  begin
    // ensure it's not part of "->" or similar; here only + and - binary
    Op := S[P];
    Inc(P);
    R := ParseMulMod(S, P);
    if (Op = '+') and ((Result.Kind = jvString) or (R.Kind = jvString)) then
      Result := MakeStr(ToStr(Result) + ToStr(R))
    else if (Result.Kind = jvInt) and (R.Kind = jvInt) then
    begin
      if Op = '+' then Result := MakeInt(Result.IntV + R.IntV)
      else Result := MakeInt(Result.IntV - R.IntV);
    end
    else
      Fail('cannot apply ''' + Op + ''' to these operands');
    SkipWs(S, P);
  end;
end;

function TJInterp.ParseMulMod(const S: string; var P: integer): TJValue;
var
  R: TJValue;
begin
  Result := ParsePostfix(S, P);
  SkipWs(S, P);
  while (P <= Length(S)) and (S[P] = '%') do
  begin
    Inc(P);
    R := ParsePostfix(S, P);
    if (Result.Kind <> jvInt) or (R.Kind <> jvInt) or (R.IntV = 0) then
      Fail('modulo needs nonzero integers');
    Result := MakeInt(Result.IntV mod R.IntV);
    SkipWs(S, P);
  end;
end;

// postfix: indexing [..], attribute .name, filter |name(args), method .m()
function TJInterp.ParsePostfix(const S: string; var P: integer): TJValue;
var
  Key, FilterName, AttrName: string;
  Idx, Start, ColonPos, Lo, Hi: integer;
  IdxVal: TJValue;
  HasLo, HasHi: boolean;
  Inner: string;
begin
  Result := ParsePrimary(S, P);
  SkipWs(S, P);
  while P <= Length(S) do
  begin
    if S[P] = '[' then
    begin
      // subscript: string key or integer index or slice a:b
      Inc(P);
      SkipWs(S, P);
      // gather inner up to matching ]
      Start := P;
      while (P <= Length(S)) and (S[P] <> ']') do Inc(P);
      if P > Length(S) then Fail('unterminated subscript');
      Inner := Trim(Copy(S, Start, P - Start));
      Inc(P); // skip ]
      ColonPos := Pos(':', Inner);
      if ColonPos > 0 then
      begin
        // slice messages[a:b] -- only valid on jvMessages
        if Result.Kind <> jvMessages then
          Fail('slice on non-list');
        HasLo := Trim(Copy(Inner, 1, ColonPos - 1)) <> '';
        HasHi := Trim(Copy(Inner, ColonPos + 1, MaxInt)) <> '';
        if HasLo then Lo := StrToInt(Trim(Copy(Inner, 1, ColonPos - 1)))
        else Lo := 0;
        if HasHi then
          Hi := StrToInt(Trim(Copy(Inner, ColonPos + 1, MaxInt)))
        else Hi := Result.SliceHi - Result.SliceLo;
        IdxVal := Result;
        Result.SliceLo := IdxVal.SliceLo + Lo;
        Result.SliceHi := IdxVal.SliceLo + Hi;
      end
      else if (Length(Inner) > 0) and
        ((Inner[1] = '''') or (Inner[1] = '"')) then
      begin
        // string key on a message
        Key := Copy(Inner, 2, Length(Inner) - 2);
        if Result.Kind <> jvMessage then Fail('string key on non-object');
        if Key = 'role' then Result := MakeStr(FMessages[Result.MsgIdx].Role)
        else if Key = 'content' then
          Result := MakeStr(FMessages[Result.MsgIdx].Content)
        else
          Fail('unknown message key ''' + Key + '''');
      end
      else
      begin
        // integer index into messages
        Idx := StrToInt(Inner);
        if Result.Kind <> jvMessages then Fail('index on non-list');
        if (Idx < 0) or (Result.SliceLo + Idx >= Result.SliceHi) then
          Fail('list index out of range');
        IdxVal := Result;
        FillChar(Result, SizeOf(Result), 0);
        Result.Kind := jvMessage;
        Result.MsgIdx := IdxVal.SliceLo + Idx;
      end;
    end
    else if (S[P] = '.') then
    begin
      Inc(P);
      Start := P;
      while (P <= Length(S)) and (S[P] in
        ['a'..'z', 'A'..'Z', '0'..'9', '_']) do Inc(P);
      AttrName := Copy(S, Start, P - Start);
      SkipWs(S, P);
      if (P <= Length(S)) and (S[P] = '(') then
      begin
        // method call: only .strip() supported
        Inc(P);
        SkipWs(S, P);
        if (P <= Length(S)) and (S[P] = ')') then Inc(P)
        else Fail('method args not supported');
        if AttrName = 'strip' then
          Result := MakeStr(PyStrip(ToStr(Result)))
        else
          Fail('unsupported method .' + AttrName + '()');
      end
      else
      begin
        // attribute: message.role / message.content / loop.xxx
        if Result.Kind = jvMessage then
        begin
          if AttrName = 'role' then
            Result := MakeStr(FMessages[Result.MsgIdx].Role)
          else if AttrName = 'content' then
            Result := MakeStr(FMessages[Result.MsgIdx].Content)
          else
            Fail('unknown message attribute .' + AttrName);
        end
        else if Result.Kind = jvLoop then
        begin
          if AttrName = 'index0' then Result := MakeInt(Result.LoopIndex0)
          else if AttrName = 'index' then
            Result := MakeInt(Result.LoopIndex0 + 1)
          else if AttrName = 'first' then
            Result := MakeBool(Result.LoopIndex0 = 0)
          else if AttrName = 'last' then
            Result := MakeBool(Result.LoopIndex0 = Result.LoopCount - 1)
          else
            Fail('unknown loop attribute .' + AttrName);
        end
        else
          Fail('attribute .' + AttrName + ' on unsupported value');
      end;
    end
    else if S[P] = '|' then
    begin
      Inc(P);
      SkipWs(S, P);
      Start := P;
      while (P <= Length(S)) and (S[P] in
        ['a'..'z', 'A'..'Z', '0'..'9', '_']) do Inc(P);
      FilterName := Copy(S, Start, P - Start);
      SkipWs(S, P);
      if FilterName = 'trim' then
        Result := MakeStr(PyStrip(ToStr(Result)))
      else if FilterName = 'default' then
      begin
        if (P > Length(S)) or (S[P] <> '(') then
          Fail('default filter needs an argument');
        Inc(P);
        IdxVal := ParseExpr(S, P);
        SkipWs(S, P);
        if (P > Length(S)) or (S[P] <> ')') then Fail('expected )');
        Inc(P);
        if Result.Kind = jvUndefined then Result := IdxVal;
      end
      else
        Fail('unsupported filter |' + FilterName);
    end
    else
      Break;
    SkipWs(S, P);
  end;
end;

function TJInterp.ParsePrimary(const S: string; var P: integer): TJValue;
var
  Start: integer;
  Ident, Lit, FnName, Quote: string;
  V: TJValue;
  Arg: TJValue;
begin
  SkipWs(S, P);
  if P > Length(S) then Fail('unexpected end of expression');
  if S[P] = '(' then
  begin
    Inc(P);
    Result := ParseExpr(S, P);
    SkipWs(S, P);
    if (P > Length(S)) or (S[P] <> ')') then Fail('expected )');
    Inc(P);
    Exit;
  end;
  if (S[P] = '''') or (S[P] = '"') then
  begin
    Quote := S[P];
    Inc(P);
    Start := P;
    while (P <= Length(S)) and (S[P] <> Quote[1]) do Inc(P);
    if P > Length(S) then Fail('unterminated string literal');
    Lit := Copy(S, Start, P - Start);
    Inc(P);
    Result := MakeStr(Lit);
    Exit;
  end;
  if S[P] in ['0'..'9'] then
  begin
    Start := P;
    while (P <= Length(S)) and (S[P] in ['0'..'9']) do Inc(P);
    Result := MakeInt(StrToInt(Copy(S, Start, P - Start)));
    Exit;
  end;
  if S[P] in ['a'..'z', 'A'..'Z', '_'] then
  begin
    Start := P;
    while (P <= Length(S)) and (S[P] in
      ['a'..'z', 'A'..'Z', '0'..'9', '_']) do Inc(P);
    Ident := Copy(S, Start, P - Start);
    SkipWs(S, P);
    // function call?
    if (P <= Length(S)) and (S[P] = '(') then
    begin
      FnName := Ident;
      Inc(P);
      SkipWs(S, P);
      if FnName = 'raise_exception' then
      begin
        Arg := ParseExpr(S, P);
        SkipWs(S, P);
        if (P > Length(S)) or (S[P] <> ')') then Fail('expected )');
        Inc(P);
        raise EChatTemplateError.Create(ToStr(Arg));
      end
      else
        Fail('unsupported function ' + FnName + '()');
    end;
    if LookupVar(Ident, V) then Result := V
    else Result := MakeUndefined;
    Exit;
  end;
  Fail('unexpected character ''' + S[P] + ''' in expression');
end;

// --- block execution ---

function TJInterp.FindMatchingEnd(Lo: integer;
  const OpenKw, EndKw: string): integer;
var
  I, Depth, ChunkCount: integer;
begin
  Depth := 1;
  I := Lo;
  ChunkCount := Length(FChunks);
  while I < ChunkCount do
  begin
    if FChunks[I].Kind = 'S' then
    begin
      if FChunks[I].Kw = OpenKw then Inc(Depth)
      else if FChunks[I].Kw = EndKw then
      begin
        Dec(Depth);
        if Depth = 0 then Exit(I);
      end;
    end;
    Inc(I);
  end;
  Fail('missing {% ' + EndKw + ' %}');
  Result := -1;
end;

function TJInterp.EvalFullExpr(const S: string): TJValue;
var
  P: integer;
begin
  P := 1;
  Result := ParseExpr(S, P);
  SkipWs(S, P);
  if P <= Length(S) then Fail('trailing characters in expression: ' +
    Copy(S, P, MaxInt));
end;

procedure StatementKeyword(const Body: string;
  out Kw, Rest: string);
var
  P: integer;
begin
  P := 1;
  while (P <= Length(Body)) and (Body[P] in
    ['a'..'z', 'A'..'Z', '_']) do Inc(P);
  Kw := Copy(Body, 1, P - 1);
  Rest := Trim(Copy(Body, P, MaxInt));
end;

// Executes an {% if %}...{% endif %} block. Lo points just past the {% if %}
// chunk; EndIdx is the {% endif %} chunk index. FirstCond is the if
// condition. Walks the elif/else clauses at nesting depth 0.
procedure TJInterp.ExecIf(Lo, EndIdx: integer; const FirstCond: string);
var
  I, Depth, ClauseStart: integer;
  Kw, Rest, CurCond: string;
  Taken: boolean;
begin
  CurCond := FirstCond;
  ClauseStart := Lo;
  Taken := false;
  I := Lo;
  Depth := 0;
  while I < EndIdx do
  begin
    if FChunks[I].Kind = 'S' then
    begin
      Kw := FChunks[I].Kw;
      if (Kw = 'if') or (Kw = 'for') then Inc(Depth)
      else if (Kw = 'endif') or (Kw = 'endfor') then Dec(Depth)
      else if (Depth = 0) and ((Kw = 'elif') or (Kw = 'else')) then
      begin
        // close the current clause; evaluate it if not yet taken.
        if (not Taken) and Truthy(EvalFullExpr(CurCond)) then
        begin
          ExecRange(ClauseStart, I);
          Taken := true;
        end;
        if Kw = 'elif' then CurCond := FChunks[I].Rest
        else CurCond := 'true'; // else clause always passes if reached
        ClauseStart := I + 1;
      end;
    end;
    Inc(I);
  end;
  if (not Taken) and Truthy(EvalFullExpr(CurCond)) then
    ExecRange(ClauseStart, EndIdx);
end;

// Appends S to the output buffer. A template render appends once per text
// chunk and once per {{ }} expression, so the buffer doubles instead of being
// reallocated to the exact length on every append (#23).
procedure TJInterp.Emit(const S: string);
var
  AppendLen, Needed, Capacity: integer;
begin
  AppendLen := Length(S);
  if AppendLen = 0 then Exit;
  Needed := FOutLen + AppendLen;
  Capacity := Length(FOutput);
  if Needed > Capacity then
  begin
    Capacity := Capacity * 2;
    if Capacity < Needed then Capacity := Needed;
    SetLength(FOutput, Capacity);
  end;
  Move(S[1], FOutput[FOutLen + 1], AppendLen);
  Inc(FOutLen, AppendLen);
end;

procedure TJInterp.ExecRange(Lo, Hi: integer);
var
  I, P, EndIdx, BodyStart: integer;
  Body, Kw, Rest, VarName, IterName: string;
  IterVal, Item, LoopVal, SetVal: TJValue;
  M, SliceHiM1: integer;
begin
  I := Lo;
  while I < Hi do
  begin
    case FChunks[I].Kind of
      'T': begin Emit(FChunks[I].Text); Inc(I); end;
      'O':
        begin
          Emit(ToStr(EvalFullExpr(FChunks[I].Text)));
          Inc(I);
        end;
      'S':
        begin
          Kw := FChunks[I].Kw;
          Rest := FChunks[I].Rest;
          if Kw = 'for' then
          begin
            EndIdx := FindMatchingEnd(I + 1, 'for', 'endfor');
            // parse "var in expr"
            P := 1;
            SkipWs(Rest, P);
            BodyStart := P;
            while (P <= Length(Rest)) and (Rest[P] in
              ['a'..'z', 'A'..'Z', '0'..'9', '_']) do Inc(P);
            IterName := Copy(Rest, BodyStart, P - BodyStart);
            SkipWs(Rest, P);
            if not PeekWord(Rest, P, 'in') then Fail('for: expected ''in''');
            Inc(P, 2);
            IterVal := ParseExpr(Rest, P);
            SkipWs(Rest, P);
            if P <= Length(Rest) then
              Fail('for: trailing characters after iterable');
            if IterVal.Kind <> jvMessages then
              Fail('for: only message lists are iterable');
            SliceHiM1 := IterVal.SliceHi - 1;
            for M := IterVal.SliceLo to SliceHiM1 do
            begin
              FillChar(Item, SizeOf(Item), 0);
              Item.Kind := jvMessage;
              Item.MsgIdx := M;
              SetVar(IterName, Item);
              FillChar(LoopVal, SizeOf(LoopVal), 0);
              LoopVal.Kind := jvLoop;
              LoopVal.LoopIndex0 := M - IterVal.SliceLo;
              LoopVal.LoopCount := IterVal.SliceHi - IterVal.SliceLo;
              SetVar('loop', LoopVal);
              ExecRange(I + 1, EndIdx);
            end;
            I := EndIdx + 1;
          end
          else if Kw = 'if' then
          begin
            EndIdx := FindMatchingEnd(I + 1, 'if', 'endif');
            ExecIf(I + 1, EndIdx, Rest);
            I := EndIdx + 1;
          end
          else if Kw = 'set' then
          begin
            P := Pos('=', Rest);
            if P = 0 then Fail('set: expected ''=''');
            VarName := Trim(Copy(Rest, 1, P - 1));
            SetVal := EvalFullExpr(Trim(Copy(Rest, P + 1, MaxInt)));
            SetVar(VarName, SetVal);
            Inc(I);
          end
          else if (Kw = 'endfor') or (Kw = 'endif') or (Kw = 'else') or
            (Kw = 'elif') then
            Fail('unexpected {% ' + Kw + ' %}')
          else
            Fail('unsupported statement {% ' + Kw + ' %}');
        end;
    end;
  end;
end;

function TJInterp.Render: string;
begin
  Tokenize;
  FOutput := '';
  FOutLen := 0;
  // The rendered text is at least the size of the literal parts of the
  // template; start there so short templates never grow at all.
  SetLength(FOutput, Length(FTemplate));
  ExecRange(0, Length(FChunks));
  SetLength(FOutput, FOutLen);
  Result := FOutput;
end;

function RenderChatTemplate(const Template: string;
  const Messages: array of TChatMessage;
  AddGenerationPrompt: boolean;
  const BosToken: string = ''; const EosToken: string = ''): string;
var
  Interp: TJInterp;
begin
  Interp := TJInterp.Create(Template, Messages, AddGenerationPrompt,
    BosToken, EosToken);
  try
    Result := Interp.Render;
  finally
    Interp.Free;
  end;
end;

// Dispatches to the per-format renderer. ReasoningEffort reaches only the
// formats that have a reasoning control (FormatHasReasoningControl).
// ContentSpans receives where each message's content is, in text order.
function RenderFormat(ChatFormat: TNeuralChatFormat;
  const Messages: array of TChatMessage;
  AddGenerationPrompt: boolean; out ContentSpans: TChatSpanArray;
  ReasoningEffort: TChatReasoningEffort = reDefault): string;
var
  Spans: TChatSpanArray;
begin
  ContentSpans := nil;
  case ChatFormat of
    cfChatML, cfQwen: Result := RenderChatMLCore(Messages, AddGenerationPrompt,
      ChatMLCoreOptions({InjectQwenDefaultSystem=}ChatFormat = cfQwen), Spans,
      ContentSpans);
    cfQwen3_5: Result := RenderChatMLCore(Messages, AddGenerationPrompt,
      Qwen3_5CoreOptions(ReasoningEffort), Spans, ContentSpans);
    cfQwen3_8: Result := RenderChatMLCore(Messages, AddGenerationPrompt,
      Qwen3_8CoreOptions(ReasoningEffort), Spans, ContentSpans);
    cfLlama2: Result := RenderLlama2(Messages, ContentSpans);
    cfLlama3: Result := RenderLlama3(Messages, AddGenerationPrompt,
      ContentSpans);
    cfZephyr: Result := RenderZephyr(Messages, AddGenerationPrompt,
      ContentSpans);
    cfGemma: Result := RenderGemma(Messages, AddGenerationPrompt,
      ContentSpans);
    cfGemma4: Result := RenderGemma4(Messages, AddGenerationPrompt,
      ResolveReasoningEffort(cfGemma4, ReasoningEffort) <> reOff,
      ContentSpans);
    cfPhi3: Result := RenderPhi3(Messages, AddGenerationPrompt, ContentSpans);
    cfMistral: Result := RenderMistral(Messages, ContentSpans);
    cfDeepSeek: Result := RenderDeepSeek(Messages, AddGenerationPrompt,
      ContentSpans);
    cfPhi4Mini: Result := RenderPhi4Mini(Messages, AddGenerationPrompt,
      ContentSpans);
    cfLlava: Result := RenderLlava(Messages, AddGenerationPrompt,
      ContentSpans);
    else
      raise ENeuralChatError.Create('Unknown chat format. Pass one of ' +
        'cfChatML/cfLlama2/cfLlama3/cfZephyr/cfGemma/cfPhi3/cfMistral/' +
        'cfDeepSeek/cfPhi4Mini/cfQwen/cfLlava/cfQwen3_5/cfQwen3_8/' +
        'cfGemma4 ' +
        '(auto-detection via DetectChatFormat did not recognize the ' +
        'model''s chat_template).');
  end;
end;

// Renders ChatFormat and also records the assistant-content char spans
// (1-based, into Result) for return_assistant_tokens_mask. For the ChatML
// family the span tracking is exact; for every other format the assistant
// content is located by walking the rendered output once, in message order,
// from a moving cursor (content substrings are matched left to right).
function RenderFormatWithSpans(ChatFormat: TNeuralChatFormat;
  const Messages: array of TChatMessage;
  AddGenerationPrompt: boolean; out Spans: TChatSpanArray;
  ReasoningEffort: TChatReasoningEffort = reDefault): string;
var
  Cnt, FoundAt, Cursor, MessagesHi, L: integer;
  C: string;
  ContentSpans: TChatSpanArray;
begin
  SetLength(Spans, 0);
  ContentSpans := nil;
  if (ChatFormat = cfChatML) or (ChatFormat = cfQwen) or
    (ChatFormat = cfQwen3_5) or (ChatFormat = cfQwen3_8) then
  begin
    if ChatFormat = cfQwen3_5 then
      Result := RenderChatMLCore(Messages, AddGenerationPrompt,
        Qwen3_5CoreOptions(ReasoningEffort), Spans, ContentSpans)
    else if ChatFormat = cfQwen3_8 then
      Result := RenderChatMLCore(Messages, AddGenerationPrompt,
        Qwen3_8CoreOptions(ReasoningEffort), Spans, ContentSpans)
    else
      Result := RenderChatMLCore(Messages, AddGenerationPrompt,
        ChatMLCoreOptions({InjectQwenDefaultSystem=}ChatFormat = cfQwen),
        Spans, ContentSpans);
    exit;
  end;
  Result := RenderFormat(ChatFormat, Messages, AddGenerationPrompt,
    ContentSpans, ReasoningEffort);
  // Generic span recovery: locate each assistant message's content in order.
  Cursor := 1;
  MessagesHi := High(Messages);
  for Cnt := 0 to MessagesHi do
    if Messages[Cnt].Role = 'assistant' then
    begin
      C := Messages[Cnt].Content;
      if C = '' then continue;
      L := Length(C);
      FoundAt := PosEx(C, Result, Cursor);
      if FoundAt > 0 then
      begin
        AddSpan(Spans, FoundAt, L);
        Cursor := FoundAt + L;
      end;
    end;
end;

// continue_final_message: HF appends a sentinel to the final message content,
// renders with add_generation_prompt forced off, finds the sentinel and keeps
// only the prefix up to it, then rstrips. Net effect: render the conversation
// (no generation prompt), then chop everything after the final message's
// content and rstrip. We compute it directly by rendering with the final
// message empty so we can find exactly where its content ends.
// The last content span may reach past the end of the result.
function RenderContinueFinal(ChatFormat: TNeuralChatFormat;
  const Messages: array of TChatMessage; out ContentSpans: TChatSpanArray;
  ReasoningEffort: TChatReasoningEffort = reDefault): string;
var
  Sentinel, Rendered: string;
  Tagged: TChatMessages;
  Cnt, TagLoc, MessagesHi, LeadLen: integer;
begin
  if Length(Messages) = 0 then
    raise ENeuralChatError.Create(
      'continue_final_message set but there is no final message to continue');
  // Tag the final message content with a sentinel, render without a
  // generation prompt, then truncate at the sentinel and rstrip (HF-exact).
  Sentinel := 'CONTINUE_FINAL_MESSAGE_TAG ';
  SetLength(Tagged, Length(Messages));
  MessagesHi := High(Messages);
  for Cnt := 0 to MessagesHi do Tagged[Cnt] := Messages[Cnt];
  Tagged[High(Tagged)].Content := Tagged[High(Tagged)].Content + Sentinel;
  Rendered := RenderFormat(ChatFormat, Tagged, {AddGenerationPrompt=}false,
    ContentSpans, ReasoningEffort);
  TagLoc := Pos(Trim(Sentinel), Rendered);
  if TagLoc = 0 then
    raise ENeuralChatError.Create(
      'continue_final_message: the final message did not appear in the ' +
      'rendered chat');
  Rendered := Copy(Rendered, 1, TagLoc - 1);
  Result := PyStrip(Rendered);
  // A template that opens with content (LLaVA) can lose leading blanks here:
  // move the spans with the text.
  LeadLen := Pos(Result, Rendered) - 1;
  if LeadLen > 0 then
    for Cnt := 0 to High(ContentSpans) do
      Dec(ContentSpans[Cnt].Start, LeadLen);
end;

function RenderWithOptions(ChatFormat: TNeuralChatFormat;
  const Messages: array of TChatMessage; const Options: TChatTemplateOptions;
  out ContentSpans: TChatSpanArray): string;
begin
  if Options.ContinueFinalMessage then
    Result := RenderContinueFinal(ChatFormat, Messages, ContentSpans,
      Options.ReasoningEffort)
  else
    Result := RenderFormat(ChatFormat, Messages, Options.AddGenerationPrompt,
      ContentSpans, Options.ReasoningEffort);
end;

function ApplyChatTemplate(ChatFormat: TNeuralChatFormat;
  const Messages: array of TChatMessage;
  AddGenerationPrompt: boolean = true): string;
var
  ContentSpans: TChatSpanArray;
begin
  Result := RenderFormat(ChatFormat, Messages, AddGenerationPrompt,
    ContentSpans);
end;

function ApplyChatTemplate(ChatFormat: TNeuralChatFormat;
  const Messages: array of TChatMessage;
  const Options: TChatTemplateOptions): string;
var
  ContentSpans: TChatSpanArray;
begin
  Result := RenderWithOptions(ChatFormat, Messages, Options, ContentSpans);
end;

// The marks each template writes around the contents: control tokens for
// PlainTextContent even when tokenizer.json does not flag them special.
function TemplateMarks(ChatFormat: TNeuralChatFormat): TStringArray;
begin
  case ChatFormat of
    cfChatML, cfQwen: Result := ['<|im_start|>', '<|im_end|>'];
    cfQwen3_5, cfQwen3_8:
      Result := ['<|im_start|>', '<|im_end|>', '<think>', '</think>'];
    cfLlama2:
      Result := ['<s>', '</s>', '[INST]', '[/INST]', '<<SYS>>', '<</SYS>>'];
    cfMistral: Result := ['<s>', '</s>', '[INST]', '[/INST]'];
    cfLlama3: Result := ['<|begin_of_text|>', '<|start_header_id|>',
      '<|end_header_id|>', '<|eot_id|>'];
    cfZephyr: Result := ['<|system|>', '<|user|>', '<|assistant|>', '</s>'];
    cfGemma: Result := ['<bos>', '<start_of_turn>', '<end_of_turn>'];
    cfGemma4: Result := ['<bos>', '<|turn>', '<turn|>', '<|think|>',
      csGemma4ThinkingStart, csGemma4ThinkingEnd];
    cfPhi3: Result := ['<|system|>', '<|user|>', '<|assistant|>', '<|end|>',
      '<|endoftext|>'];
    cfPhi4Mini: Result := ['<|system|>', '<|user|>', '<|assistant|>',
      '<|end|>'];
    cfDeepSeek: Result := [csDeepSeekBos, csDeepSeekEos, 'User:',
      'Assistant:'];
    cfLlava: Result := ['USER:', 'ASSISTANT:', '</s>'];
  else
    Result := nil;
  end;
end;

function OrdinaryTextMarkup(Tokenizer: TNeuralHFTokenizer;
  ChatFormat: TNeuralChatFormat): string;
var
  Mark: string;
begin
  Result := '';
  for Mark in TemplateMarks(ChatFormat) do
    if not Tokenizer.HasAddedToken(Mark) then Result := Result + ' ' + Mark;
  Delete(Result, 1, 1);
end;

function ApplyChatTemplateString(const ChatTemplate: string;
  const Messages: array of TChatMessage;
  AddGenerationPrompt: boolean = true;
  const BosToken: string = ''; const EosToken: string = ''): string;
var
  Detected: TNeuralChatFormat;
begin
  Detected := DetectChatFormat(ChatTemplate);
  if Detected <> cfUnknown then
    // Recognized family: the hardcoded renderer is the byte-pinned ground
    // truth, so prefer it over re-interpreting the Jinja.
    Result := ApplyChatTemplate(Detected, Messages, AddGenerationPrompt)
  else if Trim(ChatTemplate) = '' then
    raise EChatTemplateError.Create(
      'no chat_template available to render')
  else
    // Fallback: render the raw Jinja template via the mini-Jinja interpreter.
    Result := RenderChatTemplate(ChatTemplate, Messages,
      AddGenerationPrompt, BosToken, EosToken);
end;

procedure EncodeChat(Tokenizer: TNeuralHFTokenizer;
  ChatFormat: TNeuralChatFormat; const Messages: array of TChatMessage;
  AddGenerationPrompt: boolean; Ids: TIntegerList);
begin
  Tokenizer.Encode(
    ApplyChatTemplate(ChatFormat, Messages, AddGenerationPrompt), Ids);
end;

function EncodeChat(Tokenizer: TNeuralHFTokenizer;
  ChatFormat: TNeuralChatFormat; const Messages: array of TChatMessage;
  AddGenerationPrompt: boolean = true): TNeuralIntegerArray;
begin
  Result := Tokenizer.Encode(
    ApplyChatTemplate(ChatFormat, Messages, AddGenerationPrompt));
end;

function EncodeChat(Tokenizer: TNeuralHFTokenizer;
  ChatFormat: TNeuralChatFormat; const Messages: array of TChatMessage;
  const Options: TChatTemplateOptions): TNeuralIntegerArray;
var
  Rendered: string;
  ContentSpans: TChatSpanArray;
  ControlTexts: TStringArray;
  MessagePos: integer;
begin
  Rendered := RenderWithOptions(ChatFormat, Messages, Options, ContentSpans);
  if not Options.PlainTextContent then exit(Tokenizer.Encode(Rendered));
  ControlTexts := TemplateMarks(ChatFormat);
  for MessagePos := 0 to High(Messages) do
    ControlTexts := Concat(ControlTexts, Messages[MessagePos].LeadingTokens);
  Result := Tokenizer.EncodeWithPlainSpans(Rendered, ContentSpans,
    ControlTexts);
end;

function EncodeChatWithMask(Tokenizer: TNeuralHFTokenizer;
  ChatFormat: TNeuralChatFormat; const Messages: array of TChatMessage;
  AddGenerationPrompt: boolean;
  out AssistantMask: TNeuralIntegerArray): TNeuralIntegerArray;
var
  Spans: TChatSpanArray;
  Rendered: string;
  SegIds: TIntegerList;
  K, Cursor, EmitCnt, SpansHi: integer;

  // Encodes the substring Rendered[FromPos..ToPos) and appends its ids to
  // Result, setting the mask for the run to Assist.
  procedure EmitSegment(FromPos, ToPos: integer; Assist: boolean);
  var
    J, SegCount, SegCountM1: integer;
  begin
    if ToPos <= FromPos then exit;
    SegIds.Clear;
    Tokenizer.Encode(Copy(Rendered, FromPos, ToPos - FromPos), SegIds);
    SegCount := SegIds.Count;
    SegCountM1 := SegCount - 1;
    for J := 0 to SegCountM1 do
    begin
      if EmitCnt > High(Result) then
      begin
        SetLength(Result, EmitCnt + 64);
        SetLength(AssistantMask, EmitCnt + 64);
      end;
      Result[EmitCnt] := SegIds[J];
      if Assist then AssistantMask[EmitCnt] := 1
      else AssistantMask[EmitCnt] := 0;
      Inc(EmitCnt);
    end;
  end;

begin
  // Render once with assistant-content spans, then encode the string in
  // segments split at every span boundary: the assistant-content segments
  // carry mask=1, everything else mask=0. Segmented encoding (rather than
  // post-hoc offset alignment) is exact regardless of how the tokenizer
  // matches control/added tokens, since each segment is encoded independently.
  Rendered := RenderFormatWithSpans(ChatFormat, Messages,
    AddGenerationPrompt, Spans);
  SetLength(Result, 0);
  SetLength(AssistantMask, 0);
  EmitCnt := 0;
  SegIds := TIntegerList.Create;
  try
    Cursor := 1; // 1-based position into Rendered
    SpansHi := High(Spans);
    for K := 0 to SpansHi do
    begin
      EmitSegment(Cursor, Spans[K].Start, false);     // pre-span text
      EmitSegment(Spans[K].Start, Spans[K].Start + Spans[K].Len, true);
      Cursor := Spans[K].Start + Spans[K].Len;
    end;
    EmitSegment(Cursor, Length(Rendered) + 1, false);  // trailing text
  finally
    SegIds.Free;
  end;
  SetLength(Result, EmitCnt);
  SetLength(AssistantMask, EmitCnt);
end;

end.
