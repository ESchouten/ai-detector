import type * as v from 'valibot';
import {
	alertsTo,
	ConfigurationError,
	newId,
	normalizeRecipient,
	type alarmInput,
	type recipientInput
} from '../../configuration.ts';
import type { Config, DetectorConfig, DetectorPreset, Recipient } from '../../schema.ts';
import { withPresetTelegram } from './followed-presets.ts';

/** Whether two recipients are the same bot in the same chat, whatever they are called. */
const sameChat = (a: Recipient, b?: Recipient) => a.token === b?.token && a.chat === b.chat;

function chosen({ detectors }: Config, ids: string[]): void {
	if (!ids.every((id) => Object.hasOwn(detectors, id)))
		throw new ConfigurationError('A selected detector no longer exists.');
}

/** `presets` give the Telegram settings of the detectors that follow them. */
export function saveRecipient(
	config: Config,
	input: v.InferOutput<typeof recipientInput>,
	presets: DetectorPreset[]
): string {
	const { recipients, detectors } = config;
	const recipient = normalizeRecipient(input.recipient);
	const id = input.id ?? newId('recipient', recipients);
	if (input.id !== undefined && !Object.hasOwn(recipients, id))
		throw new ConfigurationError('This recipient no longer exists.');
	if (!input.received && !sameChat(recipient, recipients[id]))
		throw new ConfigurationError(
			'Confirm that you received the test alert before enabling new or changed connection details.'
		);
	for (const [other, saved] of Object.entries(recipients))
		if (other !== id && (saved.name === recipient.name || sameChat(saved, recipient)))
			throw new ConfigurationError('This recipient or name already exists.');
	recipients[id] = recipient;
	const selected = input.detectors;
	if (!selected) return id;
	chosen(config, selected);
	for (const [name, detector] of Object.entries(detectors)) {
		if (alertsTo(detector, id) === selected.includes(name)) continue;
		if (selected.includes(name)) detector.exporters.telegram.push({ recipient: id });
		else stopAlerts(detector, id);
		detectors[name] = withPresetTelegram(detector, presets);
	}
	return id;
}

function stopAlerts({ exporters }: DetectorConfig, recipient: string): void {
	exporters.telegram = exporters.telegram.filter((alert) => alert.recipient !== recipient);
}

export function deleteRecipient({ recipients, detectors }: Config, id: string): void {
	if (!Object.hasOwn(recipients, id))
		throw new ConfigurationError('This recipient no longer exists.');
	delete recipients[id];
	for (const detector of Object.values(detectors)) stopAlerts(detector, id);
}

/** Set up the phone alarm that these detectors ring, or change which do. */
export function saveAlarm(
	config: Config,
	{ topic, detectors }: v.InferOutput<typeof alarmInput>
): void {
	chosen(config, detectors);
	config.alarm = { ...config.alarm, topic };
	for (const [id, { exporters }] of Object.entries(config.detectors))
		exporters.alarm = detectors.includes(id);
}

export function deleteAlarm(config: Config): void {
	delete config.alarm;
	for (const { exporters } of Object.values(config.detectors)) exporters.alarm = false;
}
