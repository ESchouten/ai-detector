import { isDeepStrictEqual } from 'node:util';
import * as v from 'valibot';
import { ConfigurationError } from '../../configuration.ts';
import { phoneAlarmUrl } from '../../phone-alarm.ts';
import { DEFAULT_SCHEMA_URL } from '../../schema.ts';
import { cameraId } from './cameras.ts';

// The settings as versions up to 1.0 saved them: config.json for the detector and app.json for
// this application, which had to agree. A camera was its address, a recipient its bot and chat
// and an AI connection all its settings, each written out wherever it was used, and app.json
// told the names in lists of the same order. The first versions left names and options empty.

const text = v.string();
const filled = v.pipe(
	v.nullish(text),
	v.transform((value) => value?.trim() || undefined)
);
const list = <T>(schema: v.GenericSchema<unknown, T>) => v.nullish(v.array(schema), []);
const oneOrMore = <T>(schema: v.GenericSchema<unknown, T>) =>
	v.pipe(
		v.nullish(v.union([v.array(schema), schema]), []),
		v.transform((value) => [value].flat() as T[])
	);
const service = {
	model: v.nullish(v.union([text, v.array(text)])),
	key: v.nullish(text),
	url: v.nullish(text),
	headers: v.nullish(v.record(text, text))
};
const oldConfig = v.looseObject({
	detectors: v.array(
		v.looseObject({
			detection: v.looseObject({
				source: oneOrMore(v.pipe(text, v.trim())),
				areas: v.nullish(v.record(text, v.unknown()))
			}),
			yolo: v.nullish(v.looseObject({})),
			vlm: oneOrMore(v.looseObject(service)),
			exporters: v.nullish(
				v.looseObject({
					telegram: oneOrMore(
						v.looseObject({ token: text, chat: text, quiet: v.nullish(v.unknown()) })
					),
					webhook: oneOrMore(v.looseObject({ url: text }))
				})
			)
		})
	),
	individuals: v.nullish(v.looseObject({}))
});
const preset = { preset: filled, presetVersion: filled, autoUpdate: v.nullish(v.boolean()) };
const oldApp = v.object({
	language: filled,
	streams: list(
		v.object({
			source: v.pipe(text, v.trim()),
			label: filled,
			connection: v.nullish(v.object({ address: filled, profileToken: filled })),
			device: v.optional(v.unknown())
		})
	),
	telegrams: list(
		v.object({ label: filled, token: text, chat: text, quiet: v.nullish(v.unknown()) })
	),
	llms: list(v.object({ label: filled, ...service })),
	phoneAlarm: v.nullish(v.object({ topic: text, outages: v.optional(v.boolean()) })),
	detectors: list(v.object({ label: filled, ...preset, mode: filled })),
	// Only test versions could follow individuals.
	identity: v.nullish(v.object({ ...preset, detector: filled }))
});
type OldConfig = v.InferOutput<typeof oldConfig>;
type OldApp = v.InferOutput<typeof oldApp>;

/** config.json and app.json as they are on disk, `undefined` for one that is not there. */
export interface SavedFiles {
	config: unknown;
	app: unknown;
}

/** Whether these are settings of a version up to 1.0. */
export function isVersion10({ config, app }: SavedFiles): boolean {
	if (config !== undefined) return Array.isArray((config as { detectors?: unknown })?.detectors);
	return Array.isArray((app as { streams?: unknown } | undefined)?.streams);
}

/**
 * The ID of a camera that version 1.0 noted something about. It called a camera by the whole
 * SHA-256 of the address it was added at.
 */
export const notedCamera = (id: string): string =>
	/^[0-9a-f]{64}$/.test(id) ? id.slice(0, 12) : id;

function read<T>(name: string, schema: v.GenericSchema<unknown, T>, saved: unknown): T {
	const result = v.safeParse(schema, saved);
	if (result.success) return result.output;
	// Only where it is: the message itself can quote an address or a password.
	const fields = new Set(result.issues.map((issue) => v.getDotPath(issue) ?? '(root)'));
	throw new ConfigurationError(
		`Check ${name}: ${[...fields].join(', ')}. These settings are invalid or missing.`
	);
}

/** Entries that were told in full wherever they were used, each kept once and given an ID. */
class Shared<T extends object> {
	readonly entries: Record<string, T & { name: string }> = {};
	private readonly kind: string;
	private readonly unnamed: string;

	constructor(kind: string, unnamed: string) {
		this.kind = kind;
		this.unnamed = unnamed;
	}

	/** The ID of the entry with these settings, which is added when there is none. */
	id(settings: T, same: (known: T) => boolean, name?: string): string {
		const known = Object.keys(this.entries).find((id) => same(this.entries[id]));
		if (known) return known;
		const number = Object.keys(this.entries).length + 1;
		const id = `${this.kind}-${number}`;
		this.entries[id] = { ...settings, name: name ?? `${this.unnamed} ${number}` };
		return id;
	}
}

function cameraList({ detectors }: OldConfig, { streams }: OldApp) {
	const cameras: Record<string, object> = {};
	for (const { source, label, connection, device } of streams)
		cameras[cameraId(source)] = {
			// The first version named a camera after its address, login details included.
			...(label && label !== source && { name: label }),
			source,
			...(connection?.address && {
				onvif: { address: connection.address, profile: connection.profileToken }
			}),
			...(device !== undefined && { device })
		};
	for (const source of detectors.flatMap(({ detection }) => detection.source))
		cameras[cameraId(source)] ??= { source };
	return cameras;
}

const followed = ({ preset, presetVersion, autoUpdate }: OldApp['detectors'][number]) =>
	preset && presetVersion
		? { id: preset, version: presetVersion, auto_update: autoUpdate !== false }
		: undefined;

/** The settings of version 1.0 as the one file of the present form, still to be checked. */
export function fromVersion10(saved: SavedFiles): unknown {
	const old = read('config.json', oldConfig, saved.config ?? { detectors: [] });
	const app = read('app.json', oldApp, saved.app ?? {});
	const recipients = new Shared<{ token: string; chat: string }>('recipient', 'Telegram');
	const connections = new Shared<object>('connection', 'AI connection');

	function recipient(token: string, chat: string, quiet: unknown, name?: string): string {
		return recipients.id(
			{ token, chat, ...(quiet != null && { quiet }) },
			(known) => known.token === token && known.chat === chat,
			name
		);
	}
	function connection(
		{ model, key, url, headers }: Omit<OldApp['llms'][number], 'label'>,
		name?: string
	): string {
		const settings = {
			model: [model ?? []].flat(),
			key: key ?? null,
			url: url || null,
			headers: headers ?? {}
		};
		return connections.id(
			settings,
			(known) => isDeepStrictEqual({ ...known, name: '' }, { ...settings, name: '' }),
			name
		);
	}
	for (const { token, chat, quiet, label } of app.telegrams) recipient(token, chat, quiet, label);
	for (const { label, ...settings } of app.llms) connection(settings, label);

	const { detectors, individuals, ...shared } = old;
	const alarmUrl = app.phoneAlarm && phoneAlarmUrl(app.phoneAlarm.topic);
	const ringsAlarm = ({ url }: { url: string }) =>
		url === alarmUrl || url.startsWith(`${alarmUrl}?`);

	const converted = detectors.map(({ detection, yolo, vlm, exporters, ...detector }, index) => {
		const { source, areas, ...sampling } = detection;
		const { label, mode, ...about } = app.detectors[index] ?? {};
		const basis = followed(about);
		return {
			name: label,
			preset: basis && { ...basis, mode },
			cameras: Object.fromEntries(
				source.map((address) => [cameraId(address), { area: areas?.[address] }])
			),
			detection: sampling,
			// The first versions wrote a strategy, which none of them used.
			yolo: yolo && { ...yolo, strategy: undefined },
			...detector,
			// Without a key a question was not asked yet, or no longer.
			vlm: vlm.map(({ model, key, url, headers, ...question }) => ({
				...question,
				...(key != null && { connection: connection({ model, key, url, headers }) })
			})),
			exporters: exporters && {
				...exporters,
				telegram: exporters.telegram.map(({ token, chat, quiet, ...alert }) => ({
					...alert,
					recipient: recipient(token, chat, quiet)
				})),
				webhook: exporters.webhook.filter((webhook) => !ringsAlarm(webhook)),
				alarm: exporters.webhook.some(ringsAlarm)
			}
		};
	});
	const byId = Object.fromEntries(
		converted.map((detector, index) => [`detector-${index + 1}`, detector])
	);
	const [identity, mode] = app.identity?.preset?.split('.') ?? [];
	const follower = app.detectors.findIndex(({ label }) => label === app.identity?.detector);
	const basis = app.identity && followed(app.identity);
	return {
		$schema: DEFAULT_SCHEMA_URL,
		language: app.language,
		cameras: cameraList(old, app),
		detectors: byId,
		recipients: recipients.entries,
		ai_connections: connections.entries,
		alarm: app.phoneAlarm,
		individuals: individuals && {
			...individuals,
			preset: basis && {
				...basis,
				id: identity,
				mode,
				detector: follower < 0 ? undefined : `detector-${follower + 1}`
			}
		},
		...shared
	};
}
