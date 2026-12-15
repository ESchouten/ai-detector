import type * as v from 'valibot';
import { isDeepStrictEqual } from 'node:util';
import type {
	CameraDevice,
	Config,
	Configuration,
	DetectorPreset,
	IdentityPreset,
	LlmConnection,
	LoadedConfiguration,
	PairedDevice
} from '../../schema.ts';
import type { Locale } from '../../locales.ts';
import type { CameraMove } from '../cameras/identity.ts';
import { serialQueue } from '../serial.ts';
import {
	alertsInput,
	ConfigurationError,
	cameraInput,
	detectorInput,
	normalizeConfig,
	normalizeConfiguration,
	telegramInput,
	heartbeatInput
} from '../../configuration.ts';
import type { placeInput, providerInput } from '../../individuals.ts';
import {
	identifyCameras,
	relocateCameras,
	rememberCameraDevice,
	removeCamera,
	saveCamera
} from './cameras.ts';
import { chooseReaderCameras, fitReaders } from './readers.ts';
import { SettingsFiles, type SettingsPaths } from './settings-files.ts';
import { saveDetector, deleteDetector } from './detectors.ts';
import { saveTelegram, deleteTelegram, saveAlerts } from './telegrams.ts';
import { saveLlm, deleteLlm } from './llms.ts';
import { savePhoneAlarm, deletePhoneAlarm } from './phone-alarm.ts';
import { replaceConnections, replaceDetectorConfig, settingsRevision } from './advanced.ts';
import { recordArchiveCheck, finishCameraSetup } from './camera-setup.ts';
import {
	applyIdentity,
	followedIdentity,
	followPresets,
	forgetChangedPresets,
	newerIdentity,
	refitIdentity,
	type Watched
} from './followed-presets.ts';
import type { SettingsDocument } from '../../advanced-settings.ts';

interface Runtime {
	validate(config: Config): Promise<void>;
	apply(): Promise<void>;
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

/** What is marked per camera and place, with this place's mark on this camera, or without it for `null`. */
function markedPlaces<Marks extends Record<string, Record<string, unknown>>>(
	kept: Marks | undefined,
	source: string,
	place: string,
	mark: unknown
): Marks {
	const marks = { ...kept?.[source] };
	delete marks[place];
	if (mark !== null) marks[place] = mark;
	const marked: Record<string, Record<string, unknown>> = { ...kept, [source]: marks };
	if (!Object.keys(marks).length) delete marked[source];
	return marked as Marks;
}

/**
 * The settings of this installation and everything that may change them. Changes run one at a
 * time: read, change, check with the detector, save, then apply to the running detector.
 */
export class ConfigurationStore {
	private readonly enqueue = serialQueue();
	private readonly files: SettingsFiles;
	private runtime: () => Runtime | null;
	private language?: LanguageSource;
	private moved?: (from: string, to: string) => Promise<void>;

	/** `moved` is told of a camera's old and new address before a change of it is saved. */
	constructor(
		files: SettingsPaths,
		runtime: () => Runtime | null = () => null,
		language?: LanguageSource,
		moved?: (from: string, to: string) => Promise<void>
	) {
		this.files = new SettingsFiles(files);
		this.runtime = runtime;
		this.language = language;
		this.moved = moved;
	}

	private async load(): Promise<LoadedConfiguration> {
		const document = await this.files.load();
		this.language?.saved(document.app.language);
		return document;
	}

	private async save(document: Configuration, config = true): Promise<void> {
		await this.files.write(document, config);
		this.language?.saved(document.app.language);
	}

	/**
	 * An installation takes the language of the browser that first saves settings in it, so
	 * setup needs no language question; `saveLanguage` changes it afterwards.
	 */
	private keepLanguage(app: Configuration['app'], current?: Locale): void {
		const language = app.language ?? current ?? this.language?.requested();
		if (language) app.language = language;
	}

	async recoveryAvailable(): Promise<boolean> {
		return (await this.files.lastValid()) !== null;
	}

	restore(): Promise<void> {
		return this.enqueue(async () => {
			const saved = await this.files.lastValid();
			if (!saved) throw new ConfigurationError('No previous valid settings are available.');
			const document = identifyCameras(saved);
			// Recover settings without restoring access for a previously revoked browser.
			const devices = await this.files.recoverableDevices();
			if (devices) document.app.devices = devices;
			else delete document.app.devices;
			if (document.config.detectors.length) await this.runtime()?.validate(document.config);
			await this.files.setAside();
			await this.save(document);
			await this.applySaved(document.config);
		});
	}

	read(): Promise<LoadedConfiguration> {
		return this.enqueue(() => this.load());
	}

	/** Not queued: atomic file writes make committed access readable during slow runtime changes. */
	async readDevices(): Promise<PairedDevice[]> {
		return (await this.files.devices()) ?? [];
	}

	updateDevices(change: (devices: PairedDevice[]) => PairedDevice[]): Promise<void> {
		return this.enqueue(() => this.files.updateDevices(change));
	}

	/** Seed onboarding without starting monitoring or sending alerts. */
	initialize(
		document: Configuration,
		publishFiles: () => Promise<void>,
		resuming = false
	): Promise<void> {
		return this.enqueue(async () => {
			const next = forgetChangedPresets(
				identifyCameras(normalizeConfiguration(document.config, document.app))
			);
			const current = await this.load();
			if (current.app.devices) next.app.devices = current.app.devices;
			else delete next.app.devices;
			this.keepLanguage(next.app, current.app.language);
			if (resuming && isDeepStrictEqual(current, next)) return;
			const recoveringApp = resuming && isDeepStrictEqual(await this.files.savedApp(), next.app);
			if (
				current.config.detectors.length ||
				(!recoveringApp &&
					(current.app.streams.length || current.app.telegrams.length || current.app.llms.length))
			)
				throw new ConfigurationError(
					'This application already has a setup. Import into a new installation to avoid replacing your settings.'
				);
			if (next.config.detectors.length) await this.runtime()?.validate(next.config);
			await publishFiles();
			await this.save(next);
			await this.files.remember(next);
		});
	}

	/** With `restart` the detector starts again even when its settings stayed as they were. */
	private async persist(input: Configuration, restart = false): Promise<void> {
		const { config, app } = identifyCameras(normalizeConfiguration(input.config, input.app));
		this.keepLanguage(app);
		const previous = await this.files.savedConfig();
		const configChanged =
			previous === null || !isDeepStrictEqual(normalizeConfig(previous), config);
		const runtime = this.runtime();
		if (configChanged && config.detectors.length) await runtime?.validate(config);
		await this.save({ config, app }, configChanged);
		await this.files.remember({ config, app });
		if (configChanged || restart) await this.applySaved(config);
	}

	private async applySaved(config: Config): Promise<void> {
		const runtime = this.runtime();
		if (!runtime) return;
		try {
			if (config.detectors.length) await runtime.apply();
			else await runtime.stop();
		} catch (error) {
			// Persistence succeeded. Report the operational failure through runtime status,
			// so a client does not retry an already saved camera or detector.
			runtime.fail(error);
		}
	}

	private update<T>(
		change: (document: LoadedConfiguration) => T | Promise<T>,
		restart = false
	): Promise<T> {
		return this.enqueue(async () => {
			const document = await this.load();
			const sources = new Map(document.app.streams.map(({ id, source }) => [id, source]));
			const result = await change(document);
			for (const { id, source } of document.app.streams) {
				const from = sources.get(id);
				if (from !== undefined && from !== source) await this.moved?.(from, source);
			}
			await this.persist(document, restart);
			return result;
		});
	}

	saveCamera(input: v.InferOutput<typeof cameraInput>, pictureVerifiedAt?: string) {
		return this.update((document) => saveCamera(document, input, pictureVerifiedAt));
	}

	removeCamera(id: string): Promise<void> {
		return this.update((document) => removeCamera(document, id));
	}

	rememberCameraDevice(id: string, source: string, device: CameraDevice): Promise<void> {
		return this.update((document) => rememberCameraDevice(document, id, source, device));
	}

	relocateCameras(moves: CameraMove[]): Promise<CameraMove[]> {
		return this.update((document) => relocateCameras(document, moves));
	}

	/** `presets` give the Telegram settings of the detectors that follow them. */
	saveAlerts(
		input: v.InferOutput<typeof alertsInput>,
		presets: DetectorPreset[] = []
	): Promise<void> {
		return this.update((document) => saveAlerts(document, input, presets));
	}

	savePhoneAlarm(input: { topic: string; detectorLabels: string[] }): Promise<void> {
		return this.update((document) => savePhoneAlarm(document, input));
	}

	deletePhoneAlarm(): Promise<void> {
		return this.update((document) => deletePhoneAlarm(document));
	}

	saveLlm(input: LlmConnection & { original?: string }): Promise<void> {
		return this.update((document) => saveLlm(document, input));
	}

	deleteLlm(label: string): Promise<void> {
		return this.update((document) => deleteLlm(document, label));
	}

	recordArchiveCheck(id: string, signature: string, verifiedAt: string): Promise<void> {
		return this.update((document) => recordArchiveCheck(document, id, signature, verifiedAt));
	}

	finishSetup(monitoring: () => Promise<ReadonlySet<string>>): Promise<void> {
		return this.update(async (document) => {
			if (!document.app.streams.length)
				throw new ConfigurationError('Add a camera before finishing setup.');
			const monitored = await monitoring();
			for (const camera of document.app.streams) {
				finishCameraSetup(document, camera.id, monitored.has(camera.id));
			}
		});
	}

	saveAdvanced(target: SettingsDocument, value: unknown, revision: string): Promise<void> {
		return this.update((document) => {
			if (settingsRevision(document) !== revision)
				throw new ConfigurationError(
					'Settings changed since you opened the editor. Reload the saved settings before applying your changes.'
				);
			if (target === 'config') replaceDetectorConfig(document, value);
			else replaceConnections(document, value);
		});
	}

	saveLanguage(language: Locale): Promise<void> {
		return this.update((document) => {
			document.app.language = language;
		});
	}

	saveAlarmOutages(enabled: boolean): Promise<void> {
		return this.update((document) => {
			if (!document.app.phoneAlarm) throw new ConfigurationError('Set up the phone alarm first.');
			document.app.phoneAlarm.outages = enabled;
		});
	}

	/** Turn the detector's heartbeat on, change it, or turn it off with `null`. */
	saveHeartbeat(input: v.InferOutput<typeof heartbeatInput>): Promise<void> {
		return this.update((document) => {
			if (input) document.config.health = { ...document.config.health, ...input };
			else delete document.config.health;
		});
	}

	/** Connect Agrigate, change its address or token, or turn it off with `null`; other providers stay. */
	saveIdentityProvider(input: v.InferOutput<typeof providerInput>): Promise<void> {
		return this.update(({ config }) => {
			if (!config.individuals)
				throw new ConfigurationError('Turn on identities before connecting an identity provider.');
			const providers = config.individuals.providers;
			if (!input) {
				if (providers) delete providers.agrigate;
				fitReaders(config.individuals!);
				return;
			}
			if (!providers?.departure || !providers.finding)
				throw new ConfigurationError('This identity preset names nobody at places.');
			providers.agrigate = {
				...providers.agrigate,
				url: input.url,
				token: input.token || null
			};
			fitReaders(config.individuals!);
		});
	}

	/** Read tags on these cameras of those that follow the individuals; on none turns reading off. */
	saveReaderCameras(cameras: string[]): Promise<void> {
		return this.update((document) => {
			const sources = cameras.map((id) => {
				const source = document.app.streams.find((stream) => stream.id === id)?.source;
				if (!source) throw new ConfigurationError('This camera no longer exists.');
				return source;
			});
			chooseReaderCameras(document, sources);
		});
	}

	/**
	 * Mark where an individual comes out of a place of the identity provider in a camera's picture,
	 * pass `'auto'` to find it automatically on that camera (forcing a detector restart because the
	 * detector reads `exits.json` only on startup), or pass `null` to turn this camera off.
	 */
	savePlace({ camera, place, exit }: v.InferInput<typeof placeInput>): Promise<void> {
		return this.update(({ config, app }) => {
			const agrigate = config.individuals?.providers?.agrigate;
			const source = app.streams.find((stream) => stream.id === camera)?.source;
			if (!agrigate || !source) throw new ConfigurationError('This camera no longer exists.');
			agrigate.exits = markedPlaces(agrigate.exits, source, place, exit);
			if (!Object.keys(agrigate.exits).length) delete agrigate.exits;
		}, exit === 'auto');
	}

	/** `presets` give the Telegram settings of a detector that follows one. */
	saveDetector(
		input: v.InferOutput<typeof detectorInput>,
		presets: DetectorPreset[] = []
	): Promise<void> {
		return this.update((document) => saveDetector(document, input, presets));
	}

	/**
	 * Bring detectors that follow a preset up to date with it, and name the ones that changed.
	 * Nothing is written when all of them already are.
	 */
	followPresets(presets: DetectorPreset[]): Promise<string[]> {
		return this.enqueue(async () => {
			const document = await this.load();
			const updated = followPresets(document, presets);
			if (updated.length) await this.persist(document);
			return updated;
		});
	}

	/** Turn identities on as a preset sets them, or off with `null`. */
	/**
	 * Turn identities on as a preset sets them, or off with `null`. `watched` are the cameras its
	 * detector follows individuals on; without them it stays on the ones it has. Without
	 * `autoUpdate` identities that follow the preset already keep the settings they have, now and
	 * when the preset gets newer ones.
	 */
	saveIdentity(preset: IdentityPreset | null, watched?: Watched, autoUpdate = true): Promise<void> {
		return this.update((document) => {
			const known = (source: string) => document.app.streams.some((item) => item.source === source);
			applyIdentity(
				document,
				preset && !autoUpdate ? followedIdentity(document, preset) : preset,
				watched && { ...watched, source: watched.source.filter(known) },
				autoUpdate
			);
		});
	}

	/** Give identities that follow this preset its current settings; says whether they changed. */
	followIdentity(preset: IdentityPreset): Promise<boolean> {
		return this.enqueue(async () => {
			const document = await this.load();
			if (!newerIdentity(document, [preset])) return false;
			applyIdentity(document, preset);
			await this.persist(document);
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
				if (!(error instanceof ConfigurationError)) throw error;
			}
			const document = refitIdentity(
				await this.files.savedConfig(),
				await this.files.savedApp(),
				await presets()
			);
			if (!document) return false;
			await this.files.setAside();
			await this.save(identifyCameras(document));
			return true;
		});
	}

	deleteDetector(label: string): Promise<void> {
		return this.update((document) => deleteDetector(document, label));
	}

	saveTelegram(input: v.InferOutput<typeof telegramInput>): Promise<void> {
		return this.update((document) => saveTelegram(document, input));
	}

	deleteTelegram(label: string): Promise<void> {
		return this.update((document) => deleteTelegram(document, label));
	}
}
