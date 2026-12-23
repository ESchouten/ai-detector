import type * as Input from './generated/config.js';
import type { Locale } from './locales.ts';

// The settings as this application works with them: config.json, checked and in one form. Every
// camera, detector, recipient and AI connection has a name, and what the file may leave out or
// write as one value instead of a list is always there, as a list.

type Named<T> = Omit<T, 'name'> & { name: string };

export type Camera = Named<Input.CameraConfig>;
export type Recipient = Named<Input.RecipientConfig>;
export type AiConnection = Named<Input.AiConnectionConfig>;
/** What tells a camera apart when its network address changes. */
export type CameraDevice = Input.DeviceConfig;

export interface ExportersConfig {
	disk: Input.DiskConfig[];
	telegram: Input.TelegramConfig[];
	webhook: Input.WebhookConfig[];
	/** Whether it rings the phone alarm. */
	alarm: boolean;
}

export interface DetectorConfig extends Omit<
	Named<Input.DetectorConfig>,
	'detection' | 'exporters' | 'vlm'
> {
	detection: Input.DetectionConfig;
	exporters: ExportersConfig;
	vlm: Input.VLMConfig[];
}

/** The cameras a detector watches, by ID, each with the area it is watched in if that is a part. */
export type Watched = DetectorConfig['cameras'];

/** What the detector recognises one kind of individual with. */
export type IndividualsConfig = Input.IndividualsConfig;

export interface Config extends Omit<
	Input.Config,
	'language' | 'cameras' | 'detectors' | 'recipients' | 'ai_connections' | 'individuals'
> {
	/** The language of this installation; absent until setup or a choice records one. */
	language?: Locale;
	cameras: Record<string, Camera>;
	/** Empty until setup adds one; the detector cannot be started before that. */
	detectors: Record<string, DetectorConfig>;
	recipients: Record<string, Recipient>;
	ai_connections: Record<string, AiConnection>;
	/** By kind, such as `cow`; empty while identities are off. */
	individuals: Record<string, IndividualsConfig>;
}

export const STAGES = ['approved', 'rejected', 'unvalidated'] as const;
export type Stage = (typeof STAGES)[number];

export const DEFAULT_SCHEMA_URL =
	'https://raw.githubusercontent.com/ESchouten/ai-detector/main/config/config.schema.json';

/** A preset to choose in the detector editor. */
export interface PresetInfo {
	id: string;
	name: string;
	/** The preset's modes, from files named `<preset>.<mode>.json`, with names like the preset's. */
	modes?: { id: string; name: string }[];
}

/** What a preset sets for the alerts on Telegram, whoever they go to. */
export type TelegramSettings = Omit<Input.TelegramConfig, 'recipient'>;

export interface DetectorPreset {
	id: string;
	name: string;
	detector: DetectorConfig;
	/** Replaces the defaults in each Telegram alert of a detector that follows the preset. */
	telegram?: TelegramSettings;
}

/** An identity preset to turn on under Identities. */
export interface IdentityPreset {
	id: string;
	name: string;
	/** The kind of individual it recognises, which its file names. */
	kind: string;
	individuals: IndividualsConfig;
	/** The detector that follows the individuals, which the preset brings to the chosen cameras. */
	detector?: DetectorConfig;
}
