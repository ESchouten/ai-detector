import { command, query } from '$app/server';
import { error } from '@sveltejs/kit';
import * as v from 'valibot';
import { heartbeatInput } from '#lib/configuration.ts';
import { LOCALES } from '#lib/locales.ts';
import { configuration } from '#lib/server/configuration/index.ts';
import { configurationAction } from '#lib/server/configuration/request.ts';
import { detector } from '#lib/server/detector-service.ts';
import { settingsInBackup } from '#lib/server/settings-backup.ts';

/** All settings, as the text to edit. */
export const getSettings = query(async () => JSON.stringify(await configuration.read(), null, 2));

/** Replaces all settings; `opened` is the text that was edited, to notice changes made since. */
export const saveSettings = command(
	v.object({ text: v.string(), opened: v.string() }),
	async ({ text, opened }) => {
		let settings: unknown;
		try {
			settings = JSON.parse(text);
		} catch {
			error(400, 'Invalid JSON.');
		}
		await configurationAction(() => configuration.replace(settings, JSON.parse(opened)));
	}
);

/** Replaces all settings by those of a backup, the file as it was downloaded. */
export const restoreBackup = command(v.instance(Uint8Array), async (backup) => {
	await configurationAction(() => configuration.restore(settingsInBackup(backup)));
	await detector.initialize();
});

export const getHeartbeat = query(async () => {
	const { health } = await configuration.read();
	return health ? { url: health.url, interval: health.interval ?? 60 } : null;
});

export const saveHeartbeat = command(heartbeatInput, (input) =>
	configurationAction(() => configuration.saveHeartbeat(input))
);

/** The language of this installation: every device, and the replies sent to Telegram. */
export const setLanguage = command(v.picklist(LOCALES), (language) =>
	configurationAction(() => configuration.saveLanguage(language))
);
