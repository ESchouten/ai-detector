import type { DetectorConfig } from './schema.ts';

// A detector that is being edited stays in the browser until it is saved or given up, so that a
// person can leave for the cameras and come back.

type DraftStorage = () => Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>;
const browserStorage: DraftStorage = () => sessionStorage;

export function readDraft(key: string, storage = browserStorage): DetectorConfig | null {
	try {
		return JSON.parse(storage().getItem(key) ?? 'null') as DetectorConfig | null;
	} catch {
		// Drafts are optional: with disabled storage or a damaged draft, editing starts fresh.
		return null;
	}
}

export function writeDraft(
	key: string,
	detector: DetectorConfig | null,
	storage = browserStorage
): void {
	try {
		if (!detector) return storage().removeItem(key);
		// The addresses of webhooks and what is sent along can hold passwords.
		const exporters = { ...detector.exporters, webhook: [] };
		storage().setItem(key, JSON.stringify({ ...detector, exporters }));
	} catch {
		// A full or disabled browser store must not interrupt editing or navigation.
	}
}

/** What a draft can refer to, by ID. */
export interface DraftReferences {
	cameras: string[];
	recipients: string[];
	connections: string[];
	alarm: boolean;
}

/** The draft without what is gone meanwhile, and with the webhooks of the `opened` detector. */
export function restoreDraft(
	{ exporters, ...draft }: DetectorConfig,
	opened: DetectorConfig,
	{ cameras, recipients, connections, alarm }: DraftReferences
): DetectorConfig {
	return {
		...draft,
		cameras: Object.fromEntries(
			Object.entries(draft.cameras).filter(([id]) => cameras.includes(id))
		),
		vlm: draft.vlm.map(({ connection, ...question }) =>
			connection && connections.includes(connection) ? { ...question, connection } : question
		),
		exporters: {
			...exporters,
			telegram: exporters.telegram.filter(({ recipient }) => recipients.includes(recipient)),
			webhook: opened.exporters.webhook,
			alarm: exporters.alarm && alarm
		}
	};
}
