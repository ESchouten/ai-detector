import { isDeepStrictEqual } from 'node:util';
import type * as v from 'valibot';
import {
	normalizeConfig,
	type alarmInput,
	type cameraInput,
	type connectionInput,
	type detectorInput,
	type heartbeatInput,
	type recipientInput
} from '../../configuration.ts';
import type {
	identityInput,
	placeInput,
	providerInput,
	readerCamerasInput
} from '../../individuals.ts';
import type { Locale } from '../../locales.ts';
import type { CameraDevice, Config, DetectorPreset, IdentityPreset } from '../../schema.ts';
import { UserError } from '../../user-error.ts';
import type { CameraMove } from '../cameras/identity.ts';
import { serialQueue } from '../serial.ts';
import { deleteConnection, saveConnection } from './ai-connections.ts';
import { deleteAlarm, deleteRecipient, saveAlarm, saveRecipient } from './alerts.ts';
import {
	relocateCameras,
	rememberCameraDevice,
	removeCamera,
	saveCamera,
	savedCamera
} from './cameras.ts';
import { deleteDetector, saveDetector } from './detectors.ts';
import {
	applyIdentity,
	followPresets,
	forgetChangedPresets,
	newerIdentities,
	presetAsFollowed,
	refitIdentity,
	turnOffIdentity
} from './followed-presets.ts';
import { chooseReaderCameras } from './readers.ts';
import { dated, SettingsFiles, type SettingsPaths } from './settings-files.ts';
import { detectOn, recogniseOn } from './tasks.ts';

interface Runtime {
	validate(config: Config): Promise<void>;
	apply(): Promise<void>;
	/** Names or the language changed, for which the detector runs on. */
	rename(config: Config): void;
	stop(): Promise<void>;
	fail(error: unknown): void;
}

/** Where the store learns the interface language, and who it tells about the saved one. */
interface LanguageSource {
	/** The language the browser being answered asked for, when it stated one we have. */
	requested(): Locale | undefined;
	/** Told whenever settings are read or written, so work outside a request uses it too. */
	saved(language: Locale | undefined): void;
}

const monitors = ({ detectors }: Config) => Object.keys(detectors).length > 0;

/** What the detector uses of the settings: it is started again only when that changed. */
function forDetector(config: Config) {
	const detectors = Object.entries(config.detectors).map(([id, detector]) => ({
		...detector,
		id,
		// The alarm tells which detector rings it.
		name: detector.exporters.alarm ? detector.name : '',
		preset: undefined
	}));
	const used = (entries: Record<string, object>, ids: (string | null | undefined)[]) =>
		Object.entries(entries)
			.filter(([id]) => ids.includes(id))
			.map(([id, entry]) => ({ ...entry, id, name: '', onvif: undefined, device: undefined }));
	return {
		...config,
		language: undefined,
		detectors,
		cameras: used(
			config.cameras,
			detectors.flatMap(({ cameras }) => Object.keys(cameras))
		),
		recipients: used(
			config.recipients,
			detectors.flatMap(({ exporters }) => exporters.telegram.map(({ recipient }) => recipient))
		),
		ai_connections: used(
			config.ai_connections,
			detectors.flatMap(({ vlm }) => vlm.map(({ connection }) => connection))
		),
		alarm: config.alarm?.topic,
		individuals: Object.entries(config.individuals).map(([kind, individuals]) => ({
			...individuals,
			kind,
			preset: undefined
		}))
	};
}

/**
 * The settings of this installation and everything that may change them. Changes run one at a
 * time: read, change, check with the detector and save. The running detector then takes them over.
 */
export class ConfigurationStore {
	private readonly enqueue = serialQueue();
	private readonly files: SettingsFiles;
	private readonly runtime?: Runtime;
	private readonly language?: LanguageSource;

	constructor(files: SettingsPaths, runtime?: Runtime, language?: LanguageSource) {
		this.files = new SettingsFiles(files);
		this.runtime = runtime;
		this.language = language;
	}

	private async load(): Promise<Config> {
		const config = await this.files.load();
		this.language?.saved(config.language);
		return config;
	}

	private async save(config: Config): Promise<void> {
		await this.files.write(config);
		await this.files.remember(config);
		this.runtime?.rename(config);
		this.language?.saved(config.language);
	}

	/**
	 * An installation takes the language of the browser that first saves settings in it, so
	 * setup needs no language question; `saveLanguage` changes it afterwards.
	 */
	private keepLanguage(config: Config): void {
		const language = config.language ?? this.language?.requested();
		if (language) config.language = language;
	}

	async recoveryAvailable(): Promise<boolean> {
		return (await this.files.lastValid()) !== null;
	}

	/** Goes back to the last valid settings, when the present ones cannot be read. */
	recover(): Promise<void> {
		return this.enqueue(async () => {
			const config = await this.files.lastValid();
			if (!config) throw new UserError('No previous valid settings are available.');
			await this.replaceAll(config, 'invalid');
		});
	}

	/** Takes over the settings of a backup, whether the present ones can be read or not. */
	restore(backup: unknown): Promise<void> {
		return this.enqueue(async () => {
			const config = forgetChangedPresets(normalizeConfig(backup));
			this.keepLanguage(config);
			await this.replaceAll(config, 'replaced');
		});
	}

	private async replaceAll(config: Config, reason: string): Promise<void> {
		if (monitors(config)) await this.runtime?.validate(config);
		await this.files.setAside(dated(reason));
		await this.save(config);
		void this.apply(config);
	}

	read(): Promise<Config> {
		return this.enqueue(() => this.load());
	}

	/** With `restart` the detector starts again even when nothing changed for it. */
	private async persist(previous: Config, changed: Config, restart = false): Promise<void> {
		const config = normalizeConfig(changed);
		this.keepLanguage(config);
		const applies = restart || !isDeepStrictEqual(forDetector(previous), forDetector(config));
		if (applies && monitors(config)) await this.runtime?.validate(config);
		if (!isDeepStrictEqual(previous, config)) await this.save(config);
		if (applies) void this.apply(config);
	}

	/**
	 * Nobody waits for this: the detector first ends what it is doing, which can be a preparation of
	 * half an hour, and meanwhile every page has to read the settings.
	 */
	private async apply(config: Config): Promise<void> {
		const { runtime } = this;
		if (!runtime) return;
		try {
			if (monitors(config)) await runtime.apply();
			else await runtime.stop();
		} catch (error) {
			// Persistence succeeded. Report the operational failure through runtime status,
			// so a client does not retry an already saved camera or detector.
			runtime.fail(error);
		}
	}

	private update<T>(change: (config: Config) => T, restart = false): Promise<T> {
		return this.enqueue(async () => {
			const previous = await this.load();
			const config = structuredClone(previous);
			const result = change(config);
			await this.persist(previous, config, restart);
			return result;
		});
	}

	/** The ID of the camera that was added or changed. */
	saveCamera(input: v.InferOutput<typeof cameraInput>): Promise<string> {
		return this.update((config) => saveCamera(config, input));
	}

	removeCamera(id: string): Promise<void> {
		return this.update((config) => removeCamera(config, id));
	}

	rememberCameraDevice(id: string, source: string, device: CameraDevice): Promise<void> {
		return this.update((config) => rememberCameraDevice(config, id, source, device));
	}

	relocateCameras(moves: CameraMove[]): Promise<CameraMove[]> {
		return this.update((config) => relocateCameras(config, moves));
	}

	/** `presets` give the Telegram settings of the detectors that follow them. */
	saveRecipient(
		input: v.InferOutput<typeof recipientInput>,
		presets: DetectorPreset[] = []
	): Promise<string> {
		return this.update((config) => saveRecipient(config, input, presets));
	}

	deleteRecipient(id: string): Promise<void> {
		return this.update((config) => deleteRecipient(config, id));
	}

	saveAlarm(input: v.InferOutput<typeof alarmInput>): Promise<void> {
		return this.update((config) => saveAlarm(config, input));
	}

	deleteAlarm(): Promise<void> {
		return this.update(deleteAlarm);
	}

	saveAlarmOutages(enabled: boolean): Promise<void> {
		return this.update(({ alarm }) => {
			if (!alarm) throw new UserError('Set up the phone alarm first.');
			alarm.outages = enabled;
		});
	}

	saveConnection(input: v.InferOutput<typeof connectionInput>): Promise<string> {
		return this.update((config) => saveConnection(config, input));
	}

	deleteConnection(id: string): Promise<void> {
		return this.update((config) => deleteConnection(config, id));
	}

	/** `presets` give the Telegram settings of a detector that follows one. */
	saveDetector(
		input: v.InferOutput<typeof detectorInput>,
		presets: DetectorPreset[] = []
	): Promise<string> {
		return this.update((config) => saveDetector(config, input, presets));
	}

	deleteDetector(id: string): Promise<void> {
		return this.update((config) => deleteDetector(config, id));
	}

	/** What the setup asks: each of these presets followed on these cameras and on no others. */
	saveTasks(
		tasks: { preset: DetectorPreset | IdentityPreset; cameras: string[] }[]
	): Promise<void> {
		return this.update((config) => {
			for (const { preset, cameras } of tasks)
				if ('kind' in preset) recogniseOn(config, preset, cameras);
				else detectOn(config, preset, cameras);
		});
	}

	saveLanguage(language: Locale): Promise<void> {
		return this.update((config) => {
			config.language = language;
		});
	}

	/** Turn the detector's heartbeat on, change it, or turn it off with `null`. */
	saveHeartbeat(input: v.InferOutput<typeof heartbeatInput>): Promise<void> {
		return this.update((config) => {
			if (input) config.health = { ...config.health, ...input };
			else delete config.health;
		});
	}

	/** Replace all settings, `opened` as they were read, with those a person made of them. */
	replace(input: unknown, opened: unknown): Promise<void> {
		return this.enqueue(async () => {
			const current = await this.load();
			if (!isDeepStrictEqual(current, opened))
				throw new UserError(
					'Settings changed since you opened the editor. Reload the saved settings before applying your changes.'
				);
			await this.persist(current, forgetChangedPresets(normalizeConfig(input)));
		});
	}

	/** Connect Agrigate, change its address or token, or turn it off with `null`. */
	saveIdentityProvider(input: v.InferOutput<typeof providerInput>): Promise<void> {
		return this.update((config) => {
			config.providers = {
				...config.providers,
				agrigate: input && { url: input.url, token: input.token || null }
			};
		});
	}

	/**
	 * Mark where an individual comes out of a place of the identity provider in a camera's picture,
	 * pass `'auto'` to find it automatically on that camera (forcing a detector restart because the
	 * detector reads `exits.json` only on startup), or pass `null` to turn this camera off.
	 */
	savePlace({ camera, place, exit }: v.InferInput<typeof placeInput>): Promise<void> {
		return this.update((config) => {
			const { exits, ...settings } = savedCamera(config, camera);
			const marks = Object.entries({ ...exits?.agrigate, [place]: exit }).flatMap(([name, mark]) =>
				mark === null ? [] : [[name, mark] as const]
			);
			config.cameras[camera] = {
				...settings,
				...(marks.length && { exits: { agrigate: Object.fromEntries(marks) } })
			};
		}, exit === 'auto');
	}

	/**
	 * The readers of a kind read these cameras, of those the individuals are followed on, and no
	 * other; none turns reading off.
	 */
	saveReaderCameras({ kind, cameras }: v.InferOutput<typeof readerCamerasInput>): Promise<void> {
		return this.update((config) => {
			for (const id of cameras) savedCamera(config, id);
			chooseReaderCameras(config, kind, cameras);
		});
	}

	/**
	 * Bring detectors that follow a preset up to date with it, and name the ones that changed.
	 * Nothing is written when all of them already are.
	 */
	followPresets(presets: DetectorPreset[]): Promise<string[]> {
		return this.update((config) => followPresets(config, presets));
	}

	/**
	 * Follow the kind of individual that `preset` is for as it sets that. `watched` are the cameras
	 * its detector follows them on; without them it stays on the ones it has. Without `autoUpdate`
	 * a kind that follows the preset already keeps the settings it has, now and when the preset
	 * gets newer ones.
	 */
	saveIdentity(
		preset: IdentityPreset,
		{ id, mode, watched, autoUpdate }: v.InferOutput<typeof identityInput>
	): Promise<void> {
		return this.update((config) => {
			for (const camera of Object.keys(watched ?? {})) savedCamera(config, camera);
			applyIdentity(
				config,
				autoUpdate ? preset : presetAsFollowed(config, preset),
				{ id, mode, auto_update: autoUpdate },
				watched
			);
		});
	}

	/** No longer follow this kind of individual. */
	turnOffIdentity(kind: string): Promise<void> {
		return this.update((config) => turnOffIdentity(config, kind));
	}

	/** Give those that follow this preset its current settings; says whether they changed. */
	followIdentity(preset: IdentityPreset): Promise<boolean> {
		return this.update((config) => {
			if (!newerIdentities(config, [preset]).length) return false;
			applyIdentity(config, preset, config.individuals[preset.kind].preset!);
			return true;
		});
	}

	/**
	 * When the saved settings cannot be read, give identities that follow one of `presets` its
	 * settings again; says whether that made them readable. A newer version may ask for other
	 * identity settings than the one that saved them. The files as they were are kept beside them.
	 */
	refitIdentity(presets: () => Promise<IdentityPreset[]>): Promise<boolean> {
		return this.enqueue(async () => {
			try {
				await this.load();
				return false;
			} catch (error) {
				if (!(error instanceof UserError)) throw error;
			}
			const { settings, old } = await this.files.saved();
			const config = refitIdentity(settings, await presets());
			if (!config) return false;
			await this.files.setAside(old ? 'version-1.0' : dated('invalid'));
			await this.save(config);
			return true;
		});
	}
}
