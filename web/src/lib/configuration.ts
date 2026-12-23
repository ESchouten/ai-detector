import Ajv, { type ErrorObject, type ValidateFunction } from 'ajv';
import * as v from 'valibot';
import schema from '../../../config/config.schema.json' with { type: 'json' };
import type * as Input from './generated/config.ts';
import { isLocale } from './locales.ts';
import type { AiConnection, Config, DetectorConfig, Recipient } from './schema.ts';

export class ConfigurationError extends Error {}

const text = v.pipe(v.string(), v.trim(), v.minLength(1));
export const cameraInput = v.object({
	/** The camera to change; a new one without it. */
	id: v.optional(text),
	name: text,
	source: text,
	checkId: v.optional(text),
	/** Where it answers ONVIF; `null` for a camera whose stream address was typed. */
	onvif: v.optional(
		v.nullable(
			v.object({
				address: v.pipe(
					text,
					v.check(
						(value) => {
							const url = URL.parse(value);
							return (
								!!url &&
								['http:', 'https:'].includes(url.protocol) &&
								!(url.username || url.password || url.search || url.hash)
							);
						},
						() => 'Camera connection details must not contain login details or access tokens.'
					)
				),
				profile: v.nullish(text)
			})
		)
	)
});

// The settings of these are checked with the schema of the file itself.
export const detectorInput = v.object({ id: v.optional(text), detector: v.unknown() });
export const connectionInput = v.object({ id: v.optional(text), connection: v.unknown() });
export const recipientInput = v.object({
	id: v.optional(text),
	recipient: v.unknown(),
	/** The detectors that alert this recipient, by ID; without it, those that do now. */
	detectors: v.optional(v.array(text)),
	/** Whether a person saw the test alert arrive. */
	received: v.boolean()
});
export const alarmInput = v.object({ topic: text, detectors: v.array(text) });

/** The part of `health` shown on the Monitoring page; other options stay as set in Advanced. */
export const heartbeatInput = v.nullable(
	v.object({
		url: v.pipe(
			v.string(),
			v.trim(),
			v.url(() => 'Enter the complete address, starting with https://.'),
			v.regex(/^https?:\/\//i, () => 'Use an address that starts with http:// or https://.')
		),
		interval: v.pipe(
			v.number(),
			v.minValue(5, () => 'Use an interval of at least 5 seconds.'),
			v.maxValue(86400, () => 'Use an interval of at most one day.')
		)
	})
);

const ajv = new Ajv({ strict: false, allErrors: true });
/** The schema that the detector gives, but an installation may still have no detector. */
export const configurationSchema = {
	...schema,
	properties: {
		...schema.properties,
		detectors: { ...schema.properties.detectors, minProperties: 0 }
	}
};
const validateConfig = ajv.compile<Input.Config>(configurationSchema);
const definition = <T>(name: keyof typeof schema.$defs) =>
	ajv.compile<T>({ $defs: schema.$defs, $ref: `#/$defs/${name}` });
const validateDetector = definition<Input.DetectorConfig>('DetectorConfig');
const validateRecipient = definition<Input.RecipientConfig>('RecipientConfig');
const validateConnection = definition<Input.AiConnectionConfig>('AiConnectionConfig');

/** Ajv's message for an issue, in English, with the property or the values that it leaves out. */
function issueMessage({ instancePath, keyword, params, message }: ErrorObject): string {
	const place = instancePath || '/';
	if (keyword === 'additionalProperties')
		return /* @wc-ignore */ `${place} has unsupported property ${JSON.stringify(params.additionalProperty)}`;
	if (keyword === 'enum')
		return /* @wc-ignore */ `${place} must be one of ${params.allowedValues.map((value: unknown) => JSON.stringify(value)).join(', ')}`;
	return `${place} ${message}`;
}

function valid<T>(validate: ValidateFunction<T>, input: unknown): T {
	if (validate(input)) return input;
	throw new ConfigurationError(validate.errors!.map(issueMessage).join('\n'));
}

const listed = <T>(values: T | T[] | null | undefined): T[] =>
	values == null ? [] : Array.isArray(values) ? values : [values];

function completeDetector(
	{ name, detection, exporters, vlm, ...detector }: Input.DetectorConfig,
	unnamed: string
): DetectorConfig {
	return {
		...detector,
		name: name ?? unnamed,
		detection: detection ?? {},
		vlm: listed(vlm),
		exporters: {
			disk: listed(exporters?.disk),
			telegram: listed(exporters?.telegram),
			webhook: listed(exporters?.webhook),
			alarm: exporters?.alarm ?? false
		}
	};
}

const named = <T extends { name?: string | null }>(entry: T, unnamed: string) => ({
	...entry,
	name: entry.name ?? unnamed
});

export const normalizeDetector = (input: unknown): DetectorConfig =>
	completeDetector(valid(validateDetector, input), 'Detector');
export const normalizeRecipient = (input: unknown): Recipient =>
	named(valid(validateRecipient, input), 'Telegram');
export const normalizeConnection = (input: unknown): AiConnection =>
	named(valid(validateConnection, input), 'AI connection');

/** Each entry changed, and told its number for a name when it has none. */
function mapEntries<T, U>(
	entries: Record<string, T> | undefined,
	change: (entry: T, number: number) => U
): Record<string, U> {
	return Object.fromEntries(
		Object.entries(entries ?? {}).map(([id, entry], index) => [id, change(entry, index + 1)])
	);
}

/** What an installation's settings refer to by an ID must be there. */
function checkReferences({ cameras, detectors, recipients, ai_connections, alarm }: Config): void {
	const sources = Object.values(cameras).map(({ source }) => source);
	if (new Set(sources).size !== sources.length)
		throw new ConfigurationError('Two cameras have the same address.');
	for (const { name, cameras: watched, exporters, vlm } of Object.values(detectors)) {
		const missing = [
			...Object.keys(watched).filter((id) => !(id in cameras)),
			...exporters.telegram.map(({ recipient }) => recipient).filter((id) => !(id in recipients)),
			...vlm.flatMap(({ connection }) =>
				connection && !(connection in ai_connections) ? [connection] : []
			),
			...(exporters.alarm && !alarm ? ['alarm'] : [])
		];
		if (missing.length)
			throw new ConfigurationError(
				`Detector “${name}” uses something that is not set up: ${missing.join(', ')}.`
			);
	}
}

/**
 * The settings of config.json in the one form this application works with: a copy, as they are
 * read back from the file.
 */
export function normalizeConfig(input: unknown): Config {
	const { language, cameras, detectors, recipients, ai_connections, individuals, ...shared } =
		valid(validateConfig, JSON.parse(JSON.stringify(input)));
	const config: Config = {
		...shared,
		...(isLocale(language) && { language }),
		cameras: mapEntries(cameras, (camera, number) => ({
			...named(camera, `Camera ${number}`),
			source: camera.source.trim()
		})),
		detectors: mapEntries(detectors, (detector, number) =>
			completeDetector(detector, `Detector ${number}`)
		),
		recipients: mapEntries(recipients, (recipient, number) =>
			named(recipient, `Telegram ${number}`)
		),
		ai_connections: mapEntries(ai_connections, (connection, number) =>
			named(connection, `AI connection ${number}`)
		),
		individuals: individuals ?? {}
	};
	checkReferences(config);
	return config;
}

export type WithId<T> = T & { id: string };

/** The entries of a part of the settings, each with its ID. */
export function withIds<T extends object>(entries: Record<string, T>): WithId<T>[] {
	return Object.entries(entries).map(([id, entry]) => ({ ...entry, id }));
}

/** The ID for something that is added: the first number that is free. */
export function newId(kind: 'detector' | 'recipient' | 'connection', taken: object): string {
	for (let number = 1; ; number++)
		if (!Object.hasOwn(taken, `${kind}-${number}`)) return `${kind}-${number}`;
}

export function uniqueName(name: string, used: Iterable<string>): string {
	const names = new Set(used);
	let candidate = name;
	for (let suffix = 2; names.has(candidate); suffix++) candidate = `${name} (${suffix})`;
	return candidate;
}

/**
 * The IDs of the cameras a kind of individual is followed on: those of a detector that tracks with
 * a segmentation model, since they are recognised by their outlined pictures, unless a preset
 * brought that detector for another kind.
 */
export function followedCameras(
	{ detectors, individuals }: Pick<Config, 'detectors' | 'individuals'>,
	kind: string
): Set<string> {
	const others = Object.entries(individuals)
		.filter(([id]) => id !== kind)
		.map(([, { preset }]) => preset?.detector);
	const following = Object.entries(detectors).filter(
		([id, { yolo }]) => yolo?.tracking && yolo.task === 'segment' && !others.includes(id)
	);
	return new Set(following.flatMap(([, { cameras }]) => Object.keys(cameras)));
}

/** Whether this detector alerts the recipient with this ID. */
export const alertsTo = ({ exporters }: DetectorConfig, recipient: string): boolean =>
	exporters.telegram.some((alert) => alert.recipient === recipient);

/** The names of those that at least one of these detectors alerts. */
export function alerted(detectors: DetectorConfig[], recipients: WithId<Recipient>[]): string[] {
	return recipients
		.filter(({ id }) => detectors.some((detector) => alertsTo(detector, id)))
		.map(({ name }) => name);
}

/** What a preset gives a detector: neither its name nor its cameras, checks and delivery. */
export function detectorSettings(detector: DetectorConfig) {
	return {
		...detector,
		name: undefined,
		preset: undefined,
		cameras: undefined,
		vlm: undefined,
		exporters: undefined
	};
}
