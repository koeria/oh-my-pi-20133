import { QwenXmlInbandScanner } from "./qwen-xml";
import type { InbandScanEvent, InbandScanner } from "./types";

const TEMPLATE_OPEN = "<tool_call>";
const TEMPLATE_CLOSE = "</tool_call>";
const PLURAL_OPEN = "<tool_calls>";
const PLURAL_CLOSE = "</tool_calls>";
const FUNCTION_CLOSE = "</function";
const MAX_TAG_HOLD = 64;

/**
 * Scanner for the Qwen chat-template XML tool-call grammar that models leak into
 * the visible text channel:
 *
 * ```text
 * <tool_call>
 * <function=name>
 * <parameter=key>value</parameter>
 * </function=name>
 * </tool_call>
 * ```
 *
 * Qwen3-coder and later templates use this `<function=...>`/`<parameter=...>`
 * envelope; the older `<tool_calls><element /></tool_calls>` grammar stays with
 * {@link QwenXmlInbandScanner}. Because a leaking model can emit either shape
 * (and Qwen4 has been observed switching mid-episode), the opener decides: the
 * first `<tool_calls>` routes the whole stream to the element scanner, while
 * `<tool_call>` blocks are parsed here. Within a parameter, the value ends at
 * the first `</parameter>` — a model that re-emits template tags inside the
 * value has its call recovered with the leakage stripped instead of the markup
 * being appended to the argument. A call identical to the immediately preceding
 * one is dropped: corrupted-then-retried calls otherwise execute twice.
 */
export class QwenTemplateInbandScanner implements InbandScanner {
	#buffer = "";
	#mode: "undecided" | "template" | "plural" = "undecided";
	#insideTemplateBlock = false;
	#lastCall = "";
	readonly #plural = new QwenXmlInbandScanner();

	feed(chunk: string): InbandScanEvent[] {
		const events: InbandScanEvent[] = [];
		if (this.#mode === "plural") return this.#plural.feed(chunk);
		this.#buffer += chunk;
		if (this.#mode === "undecided" && !this.#decideMode(events)) {
			this.#emitUndecided(events);
			return events;
		}
		this.#drainTemplate(events);
		return events;
	}

	flush(): InbandScanEvent[] {
		if (this.#mode === "plural") return this.#plural.flush();
		const events: InbandScanEvent[] = [];
		if (this.#mode === "undecided") {
			if (this.#buffer.length > 0) events.push({ type: "text", text: this.#buffer });
			this.#buffer = "";
			return events;
		}
		this.#drainTemplate(events, true);
		return events;
	}

	/** `<tool_calls>` (plural) → element grammar for the rest of the stream; `<tool_call>` → template. */
	#decideMode(events: InbandScanEvent[]): boolean {
		const plural = this.#buffer.indexOf(PLURAL_OPEN);
		const template = this.#firstTemplateOpen();
		if (plural === -1 && template === -1) return false;
		if (template !== -1 && (plural === -1 || template < plural)) {
			this.#mode = "template";
			this.#insideTemplateBlock = true;
			this.#buffer = this.#buffer.slice(template + TEMPLATE_OPEN.length);
			return true;
		}
		this.#mode = "plural";
		const buffered = this.#buffer;
		this.#buffer = "";
		events.push(...this.#plural.feed(buffered));
		return true;
	}

	#firstTemplateOpen(): number {
		let from = 0;
		for (;;) {
			const idx = this.#buffer.indexOf(TEMPLATE_OPEN, from);
			if (idx < 0) return -1;
			// `<tool_calls>` shares this prefix; it belongs to the plural grammar.
			if (this.#buffer[idx + TEMPLATE_OPEN.length] !== "s") return idx;
			from = idx + 1;
		}
	}

	#emitUndecided(events: InbandScanEvent[]): void {
		// Hold back a tail that could still become one of the openers or closers.
		const held = Math.max(
			longestSuffixPrefix(this.#buffer, TEMPLATE_OPEN),
			longestSuffixPrefix(this.#buffer, PLURAL_OPEN),
			longestSuffixPrefix(this.#buffer, TEMPLATE_CLOSE),
			longestSuffixPrefix(this.#buffer, FUNCTION_CLOSE),
		);
		const visible = this.#buffer.length - held;
		if (visible > 0) {
			events.push({ type: "text", text: this.#buffer.slice(0, visible) });
			this.#buffer = this.#buffer.slice(visible);
		}
	}

	#drainTemplate(events: InbandScanEvent[], flush = false): void {
		while (this.#buffer.length > 0) {
			if (!this.#insideTemplateBlock) {
				// A retried call re-emits its closing envelope; stray closers are leakage, not prose.
				const stray = this.#buffer.match(/^\s*(<\/(?:tool_call|function[^<>]*)>)+\s*/);
				if (stray) {
					this.#buffer = this.#buffer.slice(stray[0].length);
					continue;
				}
				// An unclosed tag-shaped tail may still complete; hold it instead of leaking characters.
				const tagStart = this.#buffer.lastIndexOf("<");
				if (!flush && tagStart >= 0 && !this.#buffer.slice(tagStart).includes(">") && this.#buffer.length - tagStart <= MAX_TAG_HOLD) {
					if (tagStart > 0) events.push({ type: "text", text: this.#buffer.slice(0, tagStart) });
					this.#buffer = this.#buffer.slice(tagStart);
					break;
				}
				const open = this.#buffer.indexOf(TEMPLATE_OPEN);
				if (open >= 0) {
					if (open > 0) events.push({ type: "text", text: this.#buffer.slice(0, open) });
					this.#buffer = this.#buffer.slice(open + TEMPLATE_OPEN.length);
					this.#insideTemplateBlock = true;
					continue;
				}
				if (flush) {
					if (this.#buffer.length > 0) events.push({ type: "text", text: this.#buffer });
					this.#buffer = "";
					break;
				}
				this.#emitUndecided(events);
				break;
			}
			const close = this.#buffer.indexOf(TEMPLATE_CLOSE);
			if (close < 0) {
				if (flush) {
					const body = this.#buffer;
					this.#buffer = "";
					this.#insideTemplateBlock = false;
					this.#emitParsedBlock(body, events);
				}
				break;
			}
			const body = this.#buffer.slice(0, close);
			this.#buffer = this.#buffer.slice(close + TEMPLATE_CLOSE.length);
			this.#insideTemplateBlock = false;
			this.#emitParsedBlock(body, events);
		}
	}

	#emitParsedBlock(body: string, events: InbandScanEvent[]): void {
		const call = parseTemplateToolCall(body);
		if (!call) {
			events.push({ type: "text", text: `${TEMPLATE_OPEN}${body}` });
			return;
		}
		const signature = JSON.stringify(call);
		if (signature === this.#lastCall) return;
		this.#lastCall = signature;
		const id = `call_${crypto.randomUUID().replace(/-/g, "").slice(0, 24)}`;
		events.push({ type: "toolStart", id, name: call.name });
		events.push({ type: "toolEnd", id, name: call.name, arguments: call.arguments, rawBlock: body });
	}
}

function parseTemplateToolCall(body: string): { name: string; arguments: Record<string, unknown> } | undefined {
	const fnIdx = body.indexOf("<function=");
	if (fnIdx < 0) return undefined;
	const nameStart = fnIdx + "<function=".length;
	const nameEnd = body.indexOf(">", nameStart);
	if (nameEnd < 0) return undefined;
	const name = body.slice(nameStart, nameEnd).trim();
	if (name.length === 0 || /[<>\s]/.test(name)) return undefined;

	let rest = body.slice(nameEnd + 1);
	const args: Record<string, unknown> = {};
	for (;;) {
		const paramIdx = rest.indexOf("<parameter=");
		const fnClose = rest.indexOf("</function");
		if (paramIdx < 0 || (fnClose >= 0 && fnClose < paramIdx)) break;
		const keyStart = paramIdx + "<parameter=".length;
		const keyEnd = rest.indexOf(">", keyStart);
		if (keyEnd < 0) break;
		const key = rest.slice(keyStart, keyEnd).trim();
		if (key.length === 0) break;
		rest = rest.slice(keyEnd + 1);
		// A missing close is tolerated: the next opener or end terminates the value.
		const closeIdx = rest.indexOf("</parameter>");
		const nextParam = rest.indexOf("<parameter=");
		const end = closeIdx >= 0 && (nextParam < 0 || closeIdx < nextParam) ? closeIdx : nextParam >= 0 ? nextParam : rest.length;
		args[key] = rest.slice(0, end);
		rest = rest.slice(end + (end === closeIdx ? "</parameter>".length : 0));
	}
	return { name, arguments: args };
}

function longestSuffixPrefix(text: string, target: string): number {
	const max = Math.min(text.length, target.length - 1);
	for (let length = max; length > 0; length--) {
		if (text.endsWith(target.slice(0, length))) return length;
	}
	return 0;
}
