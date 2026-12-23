<script lang="ts">
	import { resolve } from '$app/paths';
	import CategoryDot from '#lib/components/category-dot.svelte';
	import { onMount, untrack } from 'svelte';
	import { toast } from 'svelte-sonner';
	import { Bell, BellRing, Plus } from '@lucide/svelte';
	import CameraSelection from '#lib/components/camera-selection.svelte';
	import ConfirmRemove from '#lib/components/confirm-remove.svelte';
	import * as Dialog from '#lib/components/ui/dialog/index.ts';
	import NotificationEditor from '#lib/components/notification-editor.svelte';
	import PhoneAlarmEditor from '#lib/components/phone-alarm-editor.svelte';
	import AiConnectionEditor from '#lib/components/ai-connection-editor.svelte';
	import DetectorVerification from '#lib/components/detector-verification.svelte';
	import SegmentedControl from '#lib/components/segmented-control.svelte';
	import { Button } from '#lib/components/ui/button/index.ts';
	import { Input } from '#lib/components/ui/input/index.ts';
	import { Checkbox } from '#lib/components/ui/checkbox/index.ts';
	import { Switch } from '#lib/components/ui/switch/index.ts';
	import * as Field from '#lib/components/ui/field/index.ts';
	import * as RadioGroup from '#lib/components/ui/radio-group/index.ts';
	import * as Alert from '#lib/components/ui/alert/index.ts';
	import { askThrough } from '#lib/ai-check.ts';
	import { alertsTo, type WithId } from '#lib/configuration.ts';
	import { readDraft, restoreDraft, writeDraft } from '#lib/detector-draft.ts';
	import { choosePreset, newDetector } from '#lib/detector-editor.ts';
	import { errorMessage, refresh } from '#lib/remote-calls.ts';
	import type { DetectorConfig } from '#lib/schema.ts';
	import { version } from '#lib/version.ts';
	import { getAlarm, getRecipients } from '#lib/remote/alerts.remote.ts';
	import { getConnections } from '#lib/remote/ai-connections.remote.ts';
	import { getCameras } from '#lib/remote/camera.remote.ts';
	import {
		deleteDetector,
		getDetectorPreset,
		getDetectors,
		getDetectorPresets,
		saveDetector
	} from '#lib/remote/detector.remote.ts';

	let {
		initial,
		onDone,
		onCancel,
		pending = $bindable(false)

		/** The saved detector to edit; without one, a detector is added. */
	}: {
		initial?: WithId<DetectorConfig> & { identity: boolean };
		onDone: () => Promise<void>;
		onCancel?: () => Promise<void>;
		pending?: boolean;
	} = $props();
	const [cameras, recipients, { presets, warning }, connections, detectors, alarm] = $derived(
		await Promise.all([
			getCameras(),
			getRecipients(),
			getDetectorPresets(),
			getConnections(),
			getDetectors(),
			getAlarm()
		])
	);
	// The pages key this editor by detector, so these starting values are read once.
	const { id, identity, ...opened } = untrack(
		() => initial ?? { ...newDetector(), id: undefined, identity: false }
	);
	untrack(() => {
		if (!id && cameras.length === 1) opened.cameras = { [cameras[0].id]: {} };
	});
	let detector = $state.raw<DetectorConfig>(opened);
	let addingRecipient = $state(false);
	let addingAlarm = $state(false);
	let addingConnection = $state(false);
	/** Until a person chose, a new detector's question is asked when there is one connection. */
	let suggestCheck = $state(!id);
	let error = $state('');
	const selectedPreset = $derived(presets.find((item) => item.id === detector.preset?.id));
	const mode = $derived(detector.preset?.mode ?? '');
	const modeChoices = $derived([
		{ value: '', label: 'Default' },
		...(selectedPreset?.modes ?? []).map(({ id, name }) => ({ value: id, label: name }))
	]);
	function deliver(exporters: Partial<DetectorConfig['exporters']>) {
		detector = { ...detector, exporters: { ...detector.exporters, ...exporters } };
	}
	function alertRecipient(recipient: string, alerted: boolean) {
		const others = detector.exporters.telegram.filter((alert) => alert.recipient !== recipient);
		deliver({ telegram: alerted ? [...others, { recipient }] : others });
	}

	// A version may keep detectors in another form, so each has drafts of its own.
	const draftKey = `detector-draft:${version}:${id ?? 'new'}`;
	let draftLoaded = $state(false);
	let restoredDraft = $state(false);
	onMount(() => {
		const draft = readDraft(draftKey);
		if (draft) {
			const ids = (entries: { id: string }[]) => entries.map(({ id }) => id);
			detector = restoreDraft(draft, opened, {
				cameras: ids(cameras),
				recipients: ids(recipients),
				connections: ids(connections),
				alarm: alarm.saved
			});
			suggestCheck = false;
			restoredDraft = true;
		}
		draftLoaded = true;
	});
	$effect(() => {
		if (draftLoaded) writeDraft(draftKey, detector === opened ? null : detector);
	});
	function forgetDraft() {
		draftLoaded = false;
		writeDraft(draftKey, null);
	}

	async function run(action: () => Promise<void>, failed: string) {
		pending = true;
		error = '';
		try {
			await action();
		} catch (cause) {
			error = errorMessage(cause, failed);
		} finally {
			pending = false;
		}
	}
	/** A preset is first chosen with its own settings, in none of its modes. */
	const loadPreset = (chosen: string, mode = '') =>
		run(async () => {
			const preset = await getDetectorPreset({ id: chosen, mode });
			detector = choosePreset(preset, {
				detector,
				added: !id,
				presets,
				names: detectors.filter((other) => other.id !== id).map(({ name }) => name),
				suggested: suggestCheck && connections.length === 1 ? connections[0].id : undefined
			});
		}, 'The preset could not be loaded.');
	const save = () =>
		run(async () => {
			if (!id && !detector.preset) throw new Error('Choose a preset for this detector.');
			const name = detector.name.trim();
			await saveDetector({ id, detector: { ...detector, name } });
			await refresh(getDetectors(), getCameras());
			toast.success(`Detector '${name}' saved.`);
			forgetDraft();
			await onDone();
		}, 'The detector could not be saved.');
	const remove = (saved: string) =>
		run(async () => {
			await deleteDetector(saved);
			await refresh(getDetectors(), getCameras());
			forgetDraft();
			await onDone();
		}, 'The detector could not be removed.');
</script>

<div class="flex flex-col gap-6">
	{#if restoredDraft}
		<p role="status" class="text-sm text-muted-foreground">
			Your unsaved choices were restored. Review them before saving.
		</p>
	{/if}
	{#if warning}
		<Alert.Root variant="destructive">
			<Alert.Title>Monitoring presets are unavailable</Alert.Title>
			<Alert.Description>
				{warning} You can still edit and save the current configuration.
			</Alert.Description>
		</Alert.Root>
	{/if}
	<form
		class="flex flex-col gap-8"
		onsubmit={(event) => {
			event.preventDefault();
			void save();
		}}
	>
		<Field.Set>
			<Field.Legend>What do you want to detect?</Field.Legend>
			<Field.Description>
				Choose a preset. It supplies everything needed to recognize that kind of event.
			</Field.Description>
			{#if presets.length}
				<RadioGroup.Root
					value={selectedPreset?.id ?? ''}
					onValueChange={(chosen) => void loadPreset(chosen)}
					disabled={pending || Boolean(warning)}
					aria-label="Preset"
					class="grid gap-3 sm:grid-cols-2"
				>
					{#each presets as item (item.id)}
						<label
							for={`preset-${item.id}`}
							class="flex cursor-pointer items-center gap-3 rounded-xl border bg-card px-4 py-3.5 transition-colors hover:bg-accent has-disabled:cursor-default has-disabled:opacity-60 has-data-[state=checked]:border-primary has-data-[state=checked]:bg-primary/5"
						>
							<RadioGroup.Item id={`preset-${item.id}`} value={item.id} />
							<span class="min-w-0 flex-1 text-sm font-medium">{item.name}</span>
							<CategoryDot seed={item.id} />
						</label>
					{/each}
				</RadioGroup.Root>
			{/if}
			{#if selectedPreset}
				<div class="panel divide-y">
					{#if selectedPreset.modes}
						<div class="flex flex-wrap items-center justify-between gap-x-6 gap-y-3 px-4 py-3.5">
							<p class="text-sm font-medium">Mode</p>
							<SegmentedControl
								label="Mode"
								options={modeChoices}
								value={mode}
								onChange={(mode) => void loadPreset(selectedPreset.id, mode)}
								disabled={pending}
							/>
						</div>
					{/if}
					<div class="flex items-center justify-between gap-6 px-4 py-3.5">
						<div class="flex min-w-0 flex-col">
							<label for="detector-auto-update" class="text-sm font-medium">
								Update automatically
							</label>
							<p class="text-sm text-muted-foreground">
								When a newer model is published for this preset, this detector takes it by itself,
								at start and once a day.
							</p>
						</div>
						<Switch
							id="detector-auto-update"
							checked={detector.preset?.auto_update !== false}
							onCheckedChange={(auto_update) => {
								if (detector.preset)
									detector = { ...detector, preset: { ...detector.preset, auto_update } };
							}}
							disabled={pending}
						/>
					</div>
				</div>
			{/if}
			{#if !selectedPreset && id}
				<p class="text-sm text-muted-foreground">
					This detector uses its own settings and does not get new models automatically. Choosing a
					preset replaces them.
				</p>
			{/if}
		</Field.Set>

		<!-- A new detector is named after its preset; ask only once there is a name to change. -->
		{#if id || detector.preset}
			<Field.Field class="max-w-md">
				<Field.Label for="detector-name">Detector name</Field.Label>
				<Input
					id="detector-name"
					bind:value={() => detector.name, (name) => (detector = { ...detector, name })}
					required
					disabled={pending}
					placeholder="Example: Calving pen watch"
				/>
			</Field.Field>
		{/if}

		{#if cameras.length}
			<CameraSelection
				{cameras}
				bind:watched={() => detector.cameras, (cameras) => (detector = { ...detector, cameras })}
				disabled={pending}
			/>
		{:else}
			<Alert.Root>
				<Alert.Title>Add a camera first</Alert.Title>
				<Alert.Description>
					A detector watches cameras you have connected.

					<Button href={resolve('streams/add')} variant="outline" size="sm" class="mt-2">
						<Plus data-icon="inline-start" aria-hidden="true" />Add cameras
					</Button>
				</Alert.Description>
			</Alert.Root>
		{/if}

		<Field.Set>
			<Field.Legend>
				Messages <span class="font-normal text-muted-foreground">(optional)</span>
			</Field.Legend>
			<Field.Description>
				Send a Telegram message with the footage when this detector sees something.
			</Field.Description>
			{#if recipients.length}
				<div class="panel divide-y overflow-hidden">
					{#each recipients as recipient (recipient.id)}
						<label
							for={`alert-${recipient.id}`}
							class="flex cursor-pointer items-center gap-3 px-4 py-3 transition-colors hover:bg-accent/60"
						>
							<Checkbox
								id={`alert-${recipient.id}`}
								disabled={pending}
								checked={alertsTo(detector, recipient.id)}
								onCheckedChange={(checked) => alertRecipient(recipient.id, checked)}
							/>
							<span class="text-sm font-medium">{recipient.name}</span>
						</label>
					{/each}
				</div>
			{/if}
			<Button
				variant="outline"
				class="self-start"
				disabled={pending}
				onclick={() => (addingRecipient = true)}
			>
				<Bell data-icon="inline-start" aria-hidden="true" />{recipients.length
					? 'Connect another phone or group'
					: 'Connect Telegram'}
			</Button>
		</Field.Set>

		<Field.Set>
			<Field.Legend>
				Alarm <span class="font-normal text-muted-foreground">(optional)</span>
			</Field.Legend>
			<Field.Description>
				Ring your phone loudly through the free ntfy app, also at night, with a picture.
			</Field.Description>
			{#if alarm.saved}
				<label
					for="phone-alarm"
					class="panel flex cursor-pointer items-center gap-3 px-4 py-3 transition-colors hover:bg-accent/60"
				>
					<Checkbox
						id="phone-alarm"
						disabled={pending}
						checked={detector.exporters.alarm}
						onCheckedChange={(alarm) => deliver({ alarm })}
					/>
					<span class="flex flex-col">
						<span class="text-sm font-medium">Ring the phone alarm</span>
						<span class="text-sm text-muted-foreground">A loud alarm through the ntfy app.</span>
					</span>
				</label>
			{:else}
				<Button
					variant="outline"
					class="self-start"
					disabled={pending}
					onclick={() => (addingAlarm = true)}
				>
					<BellRing data-icon="inline-start" aria-hidden="true" />Connect ntfy
				</Button>
			{/if}
		</Field.Set>

		<DetectorVerification
			bind:detector
			{connections}
			disabled={pending}
			addConnection={() => (addingConnection = true)}
			onChoose={() => (suggestCheck = false)}
		/>

		{#if error}
			<Alert.Root variant="destructive">
				<Alert.Title>Could not update detector</Alert.Title>
				<Alert.Description>{error}</Alert.Description>
			</Alert.Root>
		{/if}
		<div class="flex flex-wrap gap-3">
			<Button type="submit" disabled={pending || !Object.keys(detector.cameras).length}>
				{pending ? 'Saving…' : 'Save detector'}
			</Button>
			{#if onCancel}
				<Button
					onclick={async () => {
						forgetDraft();
						await onCancel?.();
					}}
					disabled={pending}
					variant="outline"
				>
					Cancel
				</Button>
			{/if}
		</div>

		{#if id}
			<ConfirmRemove
				trigger="Remove this detector…"
				title={`Remove “${opened.name}”?`}
				description="This stops this detector on all of its cameras. Other detectors, camera connections and saved recordings are kept. This cannot be undone."
				keep="Keep detector"
				confirm="Remove detector"
				disabled={pending}
				onConfirm={() => remove(id)}
			/>
		{/if}
	</form>
</div>

<Dialog.Root bind:open={addingConnection}>
	<Dialog.Content class="max-h-[90dvh] overflow-y-auto sm:max-w-xl">
		<Dialog.Header>
			<Dialog.Title>Connect AI check</Dialog.Title>
			<Dialog.Description>
				Your detector changes stay here until you save the detector.
			</Dialog.Description>
		</Dialog.Header>
		<AiConnectionEditor
			onSaved={(connection) => {
				detector = askThrough(detector, connection);
				addingConnection = false;
			}}
			onCancel={() => (addingConnection = false)}
		/>
	</Dialog.Content>
</Dialog.Root>

<Dialog.Root bind:open={addingRecipient}>
	<Dialog.Content class="max-h-[90dvh] overflow-y-auto sm:max-w-xl">
		<Dialog.Header>
			<Dialog.Title>Connect Telegram</Dialog.Title>
			<Dialog.Description>
				Your detector changes stay here until you save the detector.
			</Dialog.Description>
		</Dialog.Header>
		<NotificationEditor
			inline
			onSaved={(recipient) => {
				if (!alertsTo(detector, recipient)) alertRecipient(recipient, true);
				addingRecipient = false;
			}}
			onCancel={() => (addingRecipient = false)}
		/>
	</Dialog.Content>
</Dialog.Root>

<Dialog.Root bind:open={addingAlarm}>
	<Dialog.Content class="max-h-[90dvh] overflow-y-auto sm:max-w-xl">
		<Dialog.Header>
			<Dialog.Title>Connect ntfy</Dialog.Title>
			<Dialog.Description>
				A loud alarm on your phone for each detection, also at night. Your detector changes stay
				here until you save the detector.
			</Dialog.Description>
		</Dialog.Header>
		<PhoneAlarmEditor
			inline
			onSaved={() => {
				deliver({ alarm: true });
				addingAlarm = false;
			}}
			onCancel={() => (addingAlarm = false)}
		/>
	</Dialog.Content>
</Dialog.Root>
