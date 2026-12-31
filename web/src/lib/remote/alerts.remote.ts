import { command, query } from '$app/server';
import * as v from 'valibot';
import QRCode from 'qrcode';
import { alarmInput, recipientInput, withIds } from '#lib/configuration.ts';
import { newPhoneAlarmTopic, phoneAlarmLink } from '#lib/phone-alarm.ts';
import { configuration } from '#lib/server/configuration/index.ts';
import { readPresets, validPresets } from '#lib/server/configuration/presets.ts';
import { sendPhoneAlarmTest } from '#lib/server/ntfy.ts';
import { sendTelegramTest } from '#lib/server/telegram.ts';
import { telegramPairings as pairings } from '#lib/server/telegram-service.ts';

const tokenInput = v.object({ token: v.pipe(v.string(), v.trim(), v.minLength(1)) });
const pairingInput = v.object({ id: v.pipe(v.string(), v.minLength(1)) });

export const beginTelegramPairing = command(
	v.object({
		...tokenInput.entries,
		destination: v.picklist(['private', 'group', 'channel'])
	}),
	({ token, destination }) => pairings.begin(token, destination)
);
export const pollTelegramPairing = command(pairingInput, ({ id }) => pairings.poll(id));
export const cancelTelegramPairing = command(pairingInput, ({ id }) => pairings.cancel(id));
export const testTelegram = command(
	v.object({ ...tokenInput.entries, chat: v.pipe(v.string(), v.trim(), v.minLength(1)) }),
	({ token, chat }) => sendTelegramTest(token, chat)
);

export const getRecipients = query(async () => withIds((await configuration.read()).recipients));

export const saveRecipient = command(recipientInput, async (input) =>
	configuration.saveRecipient(input, await validPresets(readPresets))
);
export const deleteRecipient = command(v.string(), (id) => configuration.deleteRecipient(id));

/** The saved phone alarm, or a new topic to set one up with. */
export const getAlarm = query(async () => {
	const { alarm } = await configuration.read();
	const topic = alarm?.topic ?? newPhoneAlarmTopic();
	return {
		topic,
		saved: !!alarm,
		outages: alarm?.outages === true,
		link: phoneAlarmLink(topic),
		// Phone cameras open only web addresses, so the code holds the name to copy into ntfy.
		qr: await QRCode.toDataURL(topic, { margin: 1, width: 256 })
	};
});

export const saveAlarm = command(alarmInput, (input) => configuration.saveAlarm(input));
export const deleteAlarm = command(() => configuration.deleteAlarm());
export const saveAlarmOutages = command(v.boolean(), (enabled) =>
	configuration.saveAlarmOutages(enabled)
);
export const testAlarm = command(v.pick(alarmInput, ['topic']), ({ topic }) =>
	sendPhoneAlarmTest(topic)
);
