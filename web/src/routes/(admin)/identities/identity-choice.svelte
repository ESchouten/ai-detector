<script lang="ts">
	import { Plus, ScanFace } from '@lucide/svelte';
	import { invalidateAll } from '$app/navigation';
	import { resolve } from '$app/paths';
	import CameraSelection from '$lib/components/camera-selection.svelte';
	import SegmentedControl from '$lib/components/segmented-control.svelte';
	import * as Alert from '$lib/components/ui/alert';
	import { Button } from '$lib/components/ui/button';
	import * as Field from '$lib/components/ui/field';
	import * as RadioGroup from '$lib/components/ui/radio-group';
	import type { Areas } from '$lib/detector-editor';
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
	const [on, recognised, choice] = $derived(
		await Promise.all([getIdentitiesFollowed(), getIdentitiesRecognised(), getIdentityPresets()])
	);
	const followed = $derived(choice.presets.find(({ id }) => id === choice.followed?.id));
	const followedMode = $derived(followed?.modes?.find(({ id }) => id === choice.followed?.mode));
	const watching = $derived(choice.cameras.filter(({ source }) => choice.source.includes(source)));
	let editing = $state(false);
	let preset = $state('');
	let mode = $state('');
	let selected = $state<string[]>([]);
	let areas = $state<Areas>();
	let pending = $state(false);
	let error = $state('');
	const chosen = $derived(choice.presets.find(({ id }) => id === preset));
	const modeChoices = $derived([
		{ value: '', label: 'Default' },
		...(chosen?.modes ?? []).map(({ id, name }) => ({ value: id, label: name }))
	]);

	function edit() {
		const [only, ...more] = choice.presets;
		preset = choice.followed?.id ?? (more.length ? '' : (only?.id ?? ''));
		mode = choice.followed?.mode ?? '';
		selected =
			choice.source.length || choice.cameras.length !== 1
				? [...choice.source]
				: [choice.cameras[0].source];
		areas = structuredClone(choice.areas);
		error = '';
		editing = true;
	}

	async function save(input: Parameters<typeof saveIdentity>[0]) {
		pending = true;
		error = '';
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
			editing = false;
		} catch (cause) {
			error = errorMessage(cause, 'Could not save settings.');
		} finally {
			pending = false;
		}
	}
</script>

<div class="panel flex flex-col gap-3 p-4">
	{#if editing}
		<form
			class="flex flex-col gap-8"
			onsubmit={(event) => {
				event.preventDefault();
				void save({
					id: preset,
					mode,
					watched: chosen?.cameras ? { source: selected, areas: $state.snapshot(areas) } : undefined
				});
			}}
		>
			<Field.Set>
				<Field.Legend>Who do you want to recognise?</Field.Legend>
				<Field.Description>
					Choose a preset. It supplies everything needed to follow them and keep their pictures.
				</Field.Description>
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
				{#if chosen?.modes}
					<div class="flex flex-wrap items-center justify-between gap-x-6 gap-y-3">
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
			<div class="flex flex-wrap gap-3">
				<Button type="submit" disabled={pending || !chosen || (chosen.cameras && !selected.length)}>
					{pending ? 'Saving…' : 'Save'}
				</Button>
				<Button variant="outline" disabled={pending} onclick={() => (editing = false)}>
					Cancel
				</Button>
			</div>
		</form>
	{:else}
		<div class="flex flex-wrap items-center gap-x-4 gap-y-3">
			<span
				class="flex size-9 shrink-0 items-center justify-center rounded-lg bg-secondary text-secondary-foreground"
			>
				<ScanFace class="size-[1.125rem]" aria-hidden="true" />
			</span>
			<div class="flex min-w-0 flex-1 basis-48 flex-col">
				{#if !on}
					<p class="text-sm font-medium">Off</p>
					<p class="text-sm text-muted-foreground">
						{#if choice.presets.length}
							Nobody is followed or recognised.
						{:else}
							There is no preset to turn on yet.
						{/if}
					</p>
				{:else if followed}
					<p class="text-sm font-medium break-words">
						{followed.name}
						{#if followedMode}
							<span class="font-normal text-muted-foreground">{followedMode.name}</span>
						{/if}
					</p>
					<p class="text-sm text-muted-foreground">
						{#if watching.length}
							Followed on {watching.map((camera) => camera.label).join(', ')}
						{:else}
							On. Newer settings of this preset are taken by themselves.
						{/if}
					</p>
				{:else}
					<p class="text-sm font-medium">Own settings</p>
					<p class="text-sm text-muted-foreground">On, as set in config.json.</p>
				{/if}
			</div>
			<div class="flex flex-wrap gap-2">
				{#if choice.presets.length}
					<Button variant="outline" size="sm" disabled={pending} onclick={edit}>
						{on ? 'Change' : 'Set up'}
					</Button>
				{/if}
				{#if on}
					<Button variant="ghost" size="sm" disabled={pending} onclick={() => save({ id: null })}>
						Turn off
					</Button>
				{/if}
			</div>
		</div>
		{#if on && !recognised}
			<p class="text-sm text-muted-foreground">
				No model recognises them yet. One has the name it is given for as long as a camera follows
				it, and its pictures are kept under that name.
			</p>
		{/if}
	{/if}
	{#if choice.warning || error}
		<p role="alert" class="text-sm text-danger-foreground">{error || choice.warning}</p>
	{/if}
</div>
