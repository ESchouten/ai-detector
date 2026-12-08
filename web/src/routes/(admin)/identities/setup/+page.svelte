<script lang="ts">
	import { untrack } from 'svelte';
	import * as v from 'valibot';
	import { Plus } from '@lucide/svelte';
	import { goto, invalidateAll } from '$app/navigation';
	import { resolve } from '$app/paths';
	import CameraSelection from '$lib/components/camera-selection.svelte';
	import ConfirmRemove from '$lib/components/confirm-remove.svelte';
	import PageHeader from '$lib/components/page-header.svelte';
	import SegmentedControl from '$lib/components/segmented-control.svelte';
	import * as Alert from '$lib/components/ui/alert';
	import { Button } from '$lib/components/ui/button';
	import * as Field from '$lib/components/ui/field';
	import { Input } from '$lib/components/ui/input';
	import * as RadioGroup from '$lib/components/ui/radio-group';
	import { Switch } from '$lib/components/ui/switch';
	import type { Areas } from '$lib/detector-editor';
	import { identityInput } from '$lib/individuals';
	import { errorMessage, refresh } from '$lib/remote-calls';
	import {
		getIdentitiesFollowed,
		getIdentitiesRecognised,
		getIdentityPresets,
		getIdentityProvider,
		saveIdentity
	} from '$lib/remote/identities.remote';

	// Identities are turned on by choosing a preset, as a detector is made from one: its file says
	// what is recognised and with which models, and identities follow that file from then on. A
	// preset can bring the detector that follows the individuals, on the cameras a person chooses.
	const [on, choice] = $derived(await Promise.all([getIdentitiesFollowed(), getIdentityPresets()]));
	// The form starts from what is saved, read once.
	const saved = untrack(() => choice);
	const [only, ...more] = saved.presets;
	let preset = $state(saved.followed?.id ?? (more.length ? '' : (only?.id ?? '')));
	let mode = $state(saved.followed?.mode ?? '');
	let autoUpdate = $state(saved.autoUpdate);
	let model = $state(saved.model);
	let selected = $state(
		saved.source.length || saved.cameras.length !== 1
			? [...saved.source]
			: [saved.cameras[0].source]
	);
	let areas = $state<Areas | undefined>(structuredClone(saved.areas));
	let pending = $state(false);
	let error = $state('');
	const chosen = $derived(choice.presets.find(({ id }) => id === preset));
	const modeChoices = $derived([
		{ value: '', label: 'Default' },
		...(chosen?.modes ?? []).map(({ id, name }) => ({ value: id, label: name }))
	]);
	const back = { href: resolve('/identities'), label: 'Identities' };

	async function save(input: Parameters<typeof saveIdentity>[0]) {
		const checked = v.safeParse(identityInput, input);
		error = checked.success ? '' : checked.issues[0].message;
		if (error) return;
		pending = true;
		try {
			await saveIdentity(input);
			await Promise.all([
				refresh(
					getIdentitiesFollowed(),
					getIdentitiesRecognised(),
					getIdentityPresets(),
					getIdentityProvider()
				),
				invalidateAll()
			]);
			await goto(back.href);
		} catch (cause) {
			error = errorMessage(cause, 'Could not save settings.');
		} finally {
			pending = false;
		}
	}
</script>

<section class="page-narrow">
	<PageHeader {back} title={on ? 'Change identities' : 'Turn on identities'} />
	{#if choice.warning}
		<Alert.Root variant="destructive">
			<Alert.Title>Identity presets are unavailable</Alert.Title>
			<Alert.Description>{choice.warning}</Alert.Description>
		</Alert.Root>
	{/if}
	<form
		class="flex flex-col gap-8"
		onsubmit={(event) => {
			event.preventDefault();
			void save({
				id: preset,
				mode,
				autoUpdate,
				model,
				watched: chosen?.cameras ? { source: selected, areas: $state.snapshot(areas) } : undefined
			});
		}}
	>
		<Field.Set>
			<Field.Legend>Who do you want to recognise?</Field.Legend>
			<Field.Description>
				Choose a preset. It supplies everything needed to follow them and keep their pictures.
			</Field.Description>
			{#if choice.presets.length}
				<RadioGroup.Root
					value={preset}
					onValueChange={(id) => {
						preset = id;
						mode = '';
					}}
					disabled={pending}
					aria-label="Preset"
					class="grid gap-3 sm:grid-cols-2"
				>
					{#each choice.presets as item (item.id)}
						<label
							for={`identity-${item.id}`}
							class="flex cursor-pointer items-center gap-3 rounded-xl border bg-card px-4 py-3.5 transition-colors hover:bg-accent has-disabled:cursor-default has-disabled:opacity-60 has-data-[state=checked]:border-primary has-data-[state=checked]:bg-primary/5"
						>
							<RadioGroup.Item id={`identity-${item.id}`} value={item.id} />
							<span class="min-w-0 flex-1 text-sm font-medium">{item.name}</span>
						</label>
					{/each}
				</RadioGroup.Root>
			{:else if !choice.warning}
				<p class="text-sm text-muted-foreground">There is no preset to turn on yet.</p>
			{/if}
			{#if chosen}
				<div class="panel divide-y">
					{#if chosen.modes}
						<div class="flex flex-wrap items-center justify-between gap-x-6 gap-y-3 px-4 py-3.5">
							<p class="text-sm font-medium">Mode</p>
							<SegmentedControl
								label="Mode"
								options={modeChoices}
								value={mode}
								onChange={(value) => (mode = value)}
								disabled={pending}
							/>
						</div>
					{/if}
					<div class="flex items-center justify-between gap-6 px-4 py-3.5">
						<div class="flex min-w-0 flex-col">
							<label for="identity-auto-update" class="text-sm font-medium">
								Update automatically
							</label>
							<p class="text-sm text-muted-foreground">
								When this preset gets newer settings, such as a newer model, identities take them by
								themselves, at start and once a day.
							</p>
						</div>
						<Switch id="identity-auto-update" bind:checked={autoUpdate} disabled={pending} />
					</div>
				</div>
				<Field.Field>
					<Field.Label for="identity-model">Your own model</Field.Label>
					<Input
						id="identity-model"
						type="text"
						bind:value={model}
						placeholder="https://…/model.onnx or /path/to/model.onnx"
						disabled={pending}
					/>
					<Field.Description>
						A link or local path on this computer to an ONNX model that recognises them, if you have
						one. Without a model they are followed and named, and their pictures are kept.
					</Field.Description>
				</Field.Field>
			{/if}
		</Field.Set>
		{#if chosen?.cameras}
			{#if choice.cameras.length}
				<CameraSelection cameras={choice.cameras} bind:selected bind:areas disabled={pending} />
			{:else}
				<Alert.Root>
					<Alert.Title>Add a camera first</Alert.Title>
					<Alert.Description>
						A detector watches cameras you have connected.
						<Button href={resolve('/streams/add')} variant="outline" size="sm" class="mt-2">
							<Plus data-icon="inline-start" aria-hidden="true" />Add cameras
						</Button>
					</Alert.Description>
				</Alert.Root>
			{/if}
		{/if}
		{#if error}
			<p role="alert" class="text-sm text-danger-foreground">{error}</p>
		{/if}
		<div class="flex flex-wrap gap-3">
			<Button type="submit" disabled={pending || !chosen || (chosen.cameras && !selected.length)}>
				{pending ? 'Saving…' : 'Save'}
			</Button>
			<Button variant="outline" href={back.href} disabled={pending}>Cancel</Button>
		</div>
		{#if on}
			<ConfirmRemove
				trigger="Turn identities off…"
				title="Turn identities off?"
				description="Individuals are no longer followed or named. The names and pictures you have, and the connection to an identity provider, are kept."
				keep="Keep identities on"
				confirm="Turn off"
				disabled={pending}
				onConfirm={() => save({ id: null })}
			/>
		{/if}
	</form>
</section>
