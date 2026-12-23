import path from 'node:path';
import { APP_CONFIG_PATH, DATA_DIRECTORY, DETECTOR_EXECUTABLE } from './application-paths';
import { ManagedDetector } from './managed-detector';
import { installationNotes, noteOutages } from './installation-notes';
import type { RuntimeStatus } from '../runtime';
import type { Config } from '../schema';
import { CameraRelocation, type RelocationWatch } from './cameras/relocation';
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

/** Every ten seconds is as precisely as a gap in the history is known. */
async function keepHistory(): Promise<Date | undefined> {
	let stopped: Date | undefined;
	try {
		stopped = await watchHistory.start();
	} catch (error) {
		webLog.warn('Could not open the camera history', error);
		return;
	}
	const timer = setInterval(async () => {
		try {
			await watchHistory.sample(
				detector.status().cameras.map(({ id, state }) => ({
					id,
					state: watchState(state)
				}))
			);
		} catch (error) {
			webLog.warn('Could not keep the camera history', error);
		}
	}, 10000);
	timer.unref();
	return stopped;
}

/** How the settings follow a camera to a new address; the settings store does it. */
type CameraMoves = Pick<RelocationWatch, 'remember' | 'relocate'>;

/**
 * While monitoring is on, the native shell keeps the computer awake, and the people who get a
 * camera's alarm hear when it is not watched, and cameras are followed to a new address.
 * `known` are the settings as read at the start, and `stopped` is when the application last ran.
 */
async function followMonitoring(
	settings: () => Promise<Config>,
	cameras: CameraMoves,
	known: Config | undefined,
	stopped: Date | undefined
): Promise<void> {
	// Whatever is wrong with the notes must not keep the server from starting.
	const notes = await installationNotes(APP_CONFIG_PATH).catch(() => undefined);
	const sample = outageWatch(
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
	// Unknown at first, so that a shell that outlived an earlier server always hears the state.
	let awake: boolean | undefined;
	const timer = setInterval(() => {
		const monitoring = detector.monitoring;
		if (monitoring !== awake) {
			awake = monitoring;
			for (const listener of process.rawListeners('aidetector:monitoring'))
				listener.call(process, monitoring);
		}
		// Whatever goes wrong with a notice must not take monitoring down with it.
		try {
			sample();
		} catch (error) {
			webLog.warn('Could not follow the cameras for outage notices', error);
		}
		void relocation.sample();
	}, 10000);
	timer.unref();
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
	await followMonitoring(prepareConfiguration, cameras, known, await keepHistory());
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
