import { strFromU8, unzipSync } from 'fflate';
import { calendarDay } from '../format.ts';
import { UserError } from '../user-error.ts';
import type { ConfigurationStore } from './configuration/store.ts';
import { fromVersion10, isVersion10 } from './configuration/version-1-0.ts';
import { zipDownload } from './zip-download.ts';

export async function backupSettings(
	configuration: ConfigurationStore,
	request: Request
): Promise<Response> {
	const config = await configuration.read();
	return zipDownload(
		`AI-Detector-settings-${calendarDay(new Date())}.zip`,
		[
			{ name: 'config.json', content: JSON.stringify(config, null, 2) + '\n' },
			{
				name: 'README.txt',
				content: `AI Detector settings backup

Includes cameras, detectors and alert settings, including saved passwords and
tokens. Keep this ZIP private.

To restore it, choose Restore a backup in Settings, or in the first step of
setting up a new installation.

Recordings, models, own presets and connected devices are not included.
`
			}
		],
		request
	);
}

/**
 * The settings in a backup, still to be checked. Version 1.0 kept them in two files, and some
 * browsers unpack what they download, so config.json by itself is a backup too.
 */
export function settingsInBackup(backup: Uint8Array): unknown {
	let config: unknown, app: unknown;
	try {
		const zipped = strFromU8(backup.subarray(0, 2)) === 'PK';
		const files = zipped ? unzipSync(backup) : { 'config.json': backup };
		config = JSON.parse(strFromU8(files['config.json']));
		if ('app.json' in files) app = JSON.parse(strFromU8(files['app.json']));
	} catch (cause) {
		throw new UserError('This file is not a settings backup of AI Detector.', { cause });
	}
	return isVersion10({ config, app }) ? fromVersion10({ config, app }) : config;
}
