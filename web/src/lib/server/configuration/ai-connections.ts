import type * as v from 'valibot';
import { askThrough, checked } from '../../ai-check.ts';
import {
	ConfigurationError,
	newId,
	normalizeConnection,
	type connectionInput
} from '../../configuration.ts';
import type { Config } from '../../schema.ts';

export function saveConnection(
	{ ai_connections, detectors }: Config,
	input: v.InferOutput<typeof connectionInput>
): string {
	const connection = normalizeConnection(input.connection);
	const first = !Object.keys(ai_connections).length;
	const id = input.id ?? newId('connection', ai_connections);
	if (input.id !== undefined && !Object.hasOwn(ai_connections, id))
		throw new ConfigurationError('This AI connection no longer exists.');
	if (
		Object.entries(ai_connections).some(
			([other, { name }]) => other !== id && name === connection.name
		)
	)
		throw new ConfigurationError('An AI connection with this name already exists.');
	ai_connections[id] = connection;
	// Until there is one, the question that a preset brings waits for it.
	if (first)
		for (const [name, detector] of Object.entries(detectors))
			if (!checked(detector)) detectors[name] = askThrough(detector, id);
	return id;
}

export function deleteConnection({ ai_connections, detectors }: Config, id: string): void {
	if (!Object.hasOwn(ai_connections, id))
		throw new ConfigurationError('This AI connection no longer exists.');
	if (Object.values(detectors).some(({ vlm }) => vlm.some(({ connection }) => connection === id)))
		throw new ConfigurationError(
			'This connection is in use. Change its detectors before removing it.'
		);
	delete ai_connections[id];
}
