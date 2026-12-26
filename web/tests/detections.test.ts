import assert from 'node:assert/strict';
import { test } from 'node:test';
import { categoryOf, recordingCategories, recordingVerdict } from '../src/lib/detections.ts';
import { settings } from './support/configuration.ts';

test('a category is called as its detector, in the colour of its preset, unless others share it', () => {
	const cameras = { gate: { source: 'camera-1' } };
	const detector = (id: string, name: string, directories: (string | undefined)[]) => ({
		name,
		cameras: { gate: {} },
		preset: { id, version: 'version' },
		exporters: { disk: directories.map((directory) => ({ directory })) }
	});
	const config = settings({
		cameras,
		detectors: {
			'detector-1': detector('people', 'Bezoek', ['visitors', 'shared']),
			'detector-2': detector('vehicles', 'Trucks', ['deliveries', 'shared', undefined]),
			'detector-3': detector('vehicles', 'Vans', ['deliveries'])
		}
	});
	const categories = recordingCategories(config);
	assert.deepEqual(categories, {
		visitors: { name: 'Bezoek', seed: 'people' },
		deliveries: { name: 'Deliveries', seed: 'vehicles' },
		shared: { name: 'Shared', seed: 'shared' }
	});
	// Recordings of a detector that is gone.
	assert.deepEqual(categoryOf(categories, 'dry cows'), { name: 'Dry cows', seed: 'dry cows' });
});

test('a recording shows who decided its outcome, and a failed AI check is not a verdict', () => {
	const automatic = { archiveStage: 'approved' as const, validated: true, dino: null };
	const unchecked = {
		archiveStage: 'unvalidated' as const,
		validated: null,
		stage: 'unvalidated' as const,
		review: null,
		dino: null
	};
	const review = {
		validated: true,
		source: 'telegram' as const,
		reviewed_at: '2026-10-03T10:00:00Z'
	};
	assert.equal(recordingVerdict({ ...unchecked, validation_error: null }), null);
	assert.deepEqual(
		recordingVerdict({ ...automatic, stage: 'approved', review: null, validation_error: null }),
		{
			source: 'Checked by AI'
		}
	);
	assert.deepEqual(
		recordingVerdict({ ...automatic, stage: 'approved', review, validation_error: null }),
		{
			source: 'Reviewed in Telegram'
		}
	);
	assert.deepEqual(
		recordingVerdict({
			...automatic,
			stage: 'rejected',
			review: { ...review, validated: false, source: 'web' },
			validation_error: 'Timed out'
		}),
		{ source: 'Reviewed by you' }
	);
	assert.deepEqual(recordingVerdict({ ...unchecked, validation_error: 'Timed out' }), {
		source: 'Not checked',
		failure: 'Timed out'
	});
});

test('false alarms show the actual rejecting step even after manual confirmation', () => {
	const event = {
		archiveStage: 'rejected' as const,
		stage: 'rejected' as const,
		review: null,
		validated: false,
		validation_error: null,
		dino: { filtered: true }
	};
	assert.deepEqual(recordingVerdict(event), { source: 'Checked by AI' });
	assert.deepEqual(recordingVerdict(event, true), { source: 'Rejected by DINOv2' });
	assert.deepEqual(recordingVerdict({ ...event, dino: { filtered: false } }, true), {
		source: 'Rejected by VLM'
	});
	const review = { validated: false, reviewed_at: '2026-10-03T10:00:00Z', source: 'web' as const };
	assert.deepEqual(recordingVerdict({ ...event, review }, true), {
		source: 'Reviewed by you',
		original: 'Rejected by DINOv2'
	});
	assert.deepEqual(
		recordingVerdict({ ...event, review, archiveStage: 'unvalidated', validated: null }, true),
		{ source: 'Reviewed by you' }
	);
	assert.deepEqual(
		recordingVerdict({ ...event, stage: 'approved', review: { ...review, validated: true } }, true),
		{ source: 'Reviewed by you' }
	);
});
