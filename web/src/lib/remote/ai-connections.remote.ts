import { command, query, getRequestEvent } from '$app/server';
import * as v from 'valibot';
import { connectionInput, normalizeConnection, withIds } from '#lib/configuration.ts';
import { configuration } from '#lib/server/configuration/index.ts';
import { detector } from '#lib/server/detector-service.ts';

export const getConnections = query(async () =>
	withIds((await configuration.read()).ai_connections)
);

export const saveConnection = command(connectionInput, (input) =>
	configuration.saveConnection(input)
);

export const deleteConnection = command(v.string(), (id) => configuration.deleteConnection(id));

/** Asks the model about a test picture, to see that it answers. */
export const testConnection = command(v.unknown(), async (input) => {
	const { signal } = getRequestEvent().request;
	await detector.testConnection(normalizeConnection(input), signal);
});
