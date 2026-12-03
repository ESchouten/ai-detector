<script lang="ts">
	import { Check, ScanFace } from '@lucide/svelte';
	import { invalidateAll } from '$app/navigation';
	import { Button } from '$lib/components/ui/button';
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
	type Preset = (typeof choice.presets)[number];
	const followed = $derived(choice.presets.find(({ id }) => id === choice.followed));
	const watching = $derived(choice.cameras.filter((camera) => camera.followed));
	// The preset being turned on, while a person chooses its cameras.
	let choosing = $state<Preset>();
	let picked = $state<string[]>([]);
	let pending = $state(false);
	let error = $state('');

	async function save(id: string | null, cameras?: string[]) {
		pending = true;
		error = '';
		try {
			await saveIdentity({ id, cameras });
			await Promise.all([
				refresh(
					getIdentitiesFollowed(),
					getIdentitiesRecognised(),
					getIdentityPresets(),
					getIdentityProvider()
				),
				invalidateAll()
			]);
			choosing = undefined;
		} catch (cause) {
			error = errorMessage(cause, 'Could not save settings.');
		} finally {
			pending = false;
		}
	}

	/** One that brings its detector asks for cameras first, unless there is nothing to choose. */
	function choose(preset: Preset) {
		const [only, ...more] = choice.cameras;
		if (!preset.cameras || watching.length) void save(preset.id);
		else if (only && !more.length) void save(preset.id, [only.id]);
		else {
			choosing = preset;
			picked = [];
		}
	}
	const toggled = (ids: string[], id: string) =>
		ids.includes(id) ? ids.filter((item) => item !== id) : [...ids, id];
</script>

<div class="panel flex flex-col gap-3 p-4">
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
						Choose what the cameras recognise.
					{:else}
						There is no identity to turn on yet.
					{/if}
				</p>
			{:else if followed}
				<p class="text-sm font-medium break-words">{followed.name}</p>
				<p class="text-sm text-muted-foreground">
					On. Newer settings of this identity are taken by themselves.
				</p>
			{:else}
				<p class="text-sm font-medium">Own settings</p>
				<p class="text-sm text-muted-foreground">On, as set in config.json.</p>
			{/if}
		</div>
		<div class="flex flex-wrap gap-2">
			{#each choice.presets as preset (preset.id)}
				{#if preset !== followed}
					<Button variant="outline" size="sm" disabled={pending} onclick={() => choose(preset)}>
						{preset.name}
					</Button>
				{/if}
			{/each}
			{#if on}
				<Button variant="ghost" size="sm" disabled={pending} onclick={() => save(null)}>
					Turn off
				</Button>
			{/if}
		</div>
	</div>
	{#if choosing}
		{@const preset = choosing}
		<div class="flex flex-col gap-3 border-t pt-3">
			{#if choice.cameras.length}
				<p class="text-sm font-medium">Which cameras follow them?</p>
				<div class="flex flex-wrap gap-2">
					{#each choice.cameras as camera (camera.id)}
						{@const chosen = picked.includes(camera.id)}
						<Button
							variant={chosen ? 'secondary' : 'outline'}
							size="sm"
							aria-pressed={chosen}
							disabled={pending}
							onclick={() => (picked = toggled(picked, camera.id))}
						>
							{#if chosen}<Check data-icon="inline-start" aria-hidden="true" />{/if}
							{camera.label}
						</Button>
					{/each}
				</div>
			{:else}
				<p class="text-sm text-muted-foreground">Connect a camera first.</p>
			{/if}
			<div class="flex flex-wrap gap-2">
				<Button
					size="sm"
					disabled={pending || !picked.length}
					onclick={() => save(preset.id, picked)}
				>
					{pending ? 'Saving…' : 'Turn on'}
				</Button>
				<Button variant="ghost" size="sm" disabled={pending} onclick={() => (choosing = undefined)}>
					Cancel
				</Button>
			</div>
		</div>
	{:else if followed?.cameras}
		<div class="flex flex-wrap items-center gap-2 border-t pt-3">
			<span class="text-sm text-muted-foreground">Followed on</span>
			{#each choice.cameras as camera (camera.id)}
				<Button
					variant={camera.followed ? 'secondary' : 'outline'}
					size="sm"
					aria-pressed={camera.followed}
					disabled={pending}
					onclick={() =>
						save(
							followed.id,
							toggled(
								watching.map(({ id }) => id),
								camera.id
							)
						)}
				>
					{#if camera.followed}<Check data-icon="inline-start" aria-hidden="true" />{/if}
					{camera.label}
				</Button>
			{/each}
		</div>
	{/if}
	{#if on && !recognised}
		<p class="text-sm text-muted-foreground">
			No model recognises them yet. One has the name it is given for as long as a camera follows it,
			and its pictures are kept under that name.
		</p>
	{/if}
	{#if choice.warning || error}
		<p role="alert" class="text-sm text-danger-foreground">{error || choice.warning}</p>
	{/if}
</div>
