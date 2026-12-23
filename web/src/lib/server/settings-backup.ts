import type { ConfigurationStore } from './configuration/store.ts';
import { zipDownload } from './zip-download.ts';

export async function backupSettings(
	configuration: ConfigurationStore,
	request: Request
): Promise<Response> {
	const config = await configuration.read();
	return zipDownload(
		`AI-Detector-settings-${new Date().toISOString().slice(0, 10)}.zip`,
		[
			{ name: 'config.json', content: JSON.stringify(config, null, 2) + '\n' },
			{
				name: 'README.txt',
				content: `AI Detector settings backup

Includes cameras, detectors and alert settings, including saved passwords and
tokens. Keep this ZIP private.

To restore into a new installation, extract the ZIP, open Settings, choose
Use existing setup and select the extracted folder. Review the imported setup
before starting monitoring. Existing setups are never overwritten by import.

Recordings, downloaded models, local video sources, custom preset files,
computer startup preferences and connected-device access are not included.
Keep any local model or video files referenced by config.json alongside this
backup, at their original relative paths, or update those paths before
importing on another computer.
`
			}
		],
		request
	);
}
