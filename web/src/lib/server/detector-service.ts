import path from 'node:path';
import { APP_CONFIG_PATH, DATA_DIRECTORY, DETECTOR_EXECUTABLE } from './application-paths';
import { ManagedDetector } from './managed-detector';
import { installationNotes, noteOutages } from './installation-notes';
import type { RuntimeStatus } from '../runtime';
import type { Config } from '../schema';
import { CameraRelocation, type RelocationWatch } from './cameras/relocation';
import { ProviderWatch } from './providers/watch';
import { outageWatch } from './outage-alerts';
import { diskSpace } from './storage';
import { recordings } from './recordings';
import { sendNtfyNotice } from './ntfy';
import { webLog } from './web-log';
import { WatchHistory } from './watch-history';
import { watchState } from '../camera-history';

export const detector = new ManagedDetector({
	executable: DETECTOR_EXECUTABLE,
	dataDirectory: DATA_DIRECTORY
});
let initialization: Promise<void> | undefined;
let storageCheckedAt = 0;
let storageWarning: string | undefined;
export const watchHistory = new WatchHistory(path.join(DATA_DIRECTORY, 'history'));
export const providerWatch = new ProviderWatch();

/** How the settings follow a camera to a new address; the settings store does it. */
type CameraMoves = Pick<RelocationWatch, 'remember' | 'relocate'>;

/** The native shell keeps the computer awake while monitoring is on. */
function wakefulness(): () => void {
	// Unknown at first, so that a shell that outlived an earlier server always hears the state.
	let awake: boolean | undefined;
	return () => {
		const { monitoring } = detector;
		if (monitoring === awake) return;
		awake = monitoring;
		for (const listener of process.rawListeners('aidetector:monitoring'))
			listener.call(process, monitoring);
	};
}

function keepHistory(): Promise<void> {
	return watchHistory.sample(
		detector.status().cameras.map(({ id, state }) => ({ id, state: watchState(state) }))
	);
}

/**
 * Looks every ten seconds at what the detector watches: the history keeps it, the people who get
 * a camera's alarm hear when it is not watched, a camera is followed to a new address, and it is
 * noted when a connected system goes away.
 * `known` are the settings as read at the start.
 */
async function followMonitoring(
	settings: () => Promise<Config>,
	cameras: CameraMoves,
	known: Config | undefined
): Promise<void> {
	// Whatever is wrong with the notes or the history must not keep the server from starting.
	const notes = await installationNotes(APP_CONFIG_PATH).catch(() => undefined);
	const looks: [string, () => unknown][] = [['keep the computer awake', wakefulness()]];
	let stopped: Date | undefined;
	try {
		stopped = await watchHistory.start();
		looks.push(['keep the camera history', keepHistory]);
	} catch (error) {
		webLog.warn('Could not open the camera history', error);
	}
	const outages = outageWatch(
		{
			monitored: detector,
			noted: notes?.outages,
			note: (outages) => noteOutages(APP_CONFIG_PATH, outages),
			settings,
			send: sendNtfyNotice,
			warn: (message, error) => webLog.warn(message, error)
		},
		known,
		// The time the application did not run is an outage only if monitoring was switched on.
		notes?.monitoring ? stopped?.getTime() : undefined
	);
	const relocation = new CameraRelocation({
		monitored: detector,
		settings,
		remember: cameras.remember,
		relocate: cameras.relocate,
		send: sendNtfyNotice,
		log: (message) => webLog.info(message),
		warn: (message, error) => webLog.warn(message, error)
	});
	looks.push(
		['tell of cameras that are not watched', outages],
		['follow cameras to a new address', () => relocation.sample()],
		[
			'ask the connected systems how they do',
			() =>
				settings().then(
					(latest) => providerWatch.look(latest),
					// Unreadable settings are reported on every page.
					() => undefined
				)
		]
	);
	setInterval(() => {
		for (const [what, look] of looks)
			// What goes wrong with one must not stop the others, nor monitoring.
			void Promise.try(look).catch((error) => webLog.warn(`Could not ${what}`, error));
	}, 10_000).unref();
}

export function initializeDetector(
	prepareConfiguration: () => Promise<Config>,
	cameras: CameraMoves
): Promise<void> {
	return (initialization ??= initialize(prepareConfiguration, cameras));
}

async function initialize(
	prepareConfiguration: () => Promise<Config>,
	cameras: CameraMoves
): Promise<void> {
	let known: Config | undefined;
	try {
		known = await prepareConfiguration();
		// The server must remain available while a first model is being prepared.
		void detector.initialize().catch((error) => detector.fail(error));
	} catch (error) {
		detector.fail(error);
	}
	await followMonitoring(prepareConfiguration, cameras, known);
	process.once('sveltekit:shutdown', (reason?: string) => detector.stop(false, reason));
	process.once('aidetector:launcher-disconnected', () => {
		detector.log.append(
			`${new Date().toISOString()} Native launcher disconnected; monitoring continues. Reopen AI Detector to restore the menu.\n`
		);
		void detector.log.flush();
	});
}

export async function detectorStatus(): Promise<RuntimeStatus> {
	if (Date.now() - storageCheckedAt > 30000) {
		storageCheckedAt = Date.now();
		try {
			const space = await diskSpace(recordings.directory);
			storageWarning = space.low
				? `Storage is almost full (${(space.available / 1024 ** 3).toFixed(1)} GB free). Free space in Settings → Storage so recordings can continue.`
				: undefined;
		} catch (error) {
			webLog.warn('Could not check recording storage', error);
		}
	}
	return { ...detector.status(), storageWarning };
}
