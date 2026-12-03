<script lang="ts">
	import { ScanFace } from '@lucide/svelte';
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
	// what is recognised and with which models, and identities follow that file from then on.
	const [on, recognised, choice] = $derived(
		await Promise.all([getIdentitiesFollowed(), getIdentitiesRecognised(), getIdentityPresets()])
	);
	const followed = $derived(choice.presets.find(({ id }) => id === choice.followed));
	let pending = $state(false);
	let error = $state('');

	async function choose(id: string | null) {
		pending = true;
		error = '';
		try {
			await saveIdentity(id);
			await Promise.all([
				refresh(
					getIdentitiesFollowed(),
					getIdentitiesRecognised(),
					getIdentityPresets(),
					getIdentityProvider()
				),
				invalidateAll()
			]);
		} catch (cause) {
			error = errorMessage(cause, 'Could not save settings.');
		} finally {
			pending = false;
		}
	}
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
					<Button variant="outline" size="sm" disabled={pending} onclick={() => choose(preset.id)}>
						{preset.name}
					</Button>
				{/if}
			{/each}
			{#if on}
				<Button variant="ghost" size="sm" disabled={pending} onclick={() => choose(null)}>
					Turn off
				</Button>
			{/if}
		</div>
	</div>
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
