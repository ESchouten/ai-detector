<script lang="ts">
	import { refreshAll } from '$app/navigation';
	import type { LiveIdentity } from '#lib/generated/contract.ts';
	import { Button } from '#lib/components/ui/button/index.ts';
	import * as Dialog from '#lib/components/ui/dialog/index.ts';
	import { Input } from '#lib/components/ui/input/index.ts';
	import { wordsFor } from '#lib/kinds/index.ts';
	import { identityGuess } from '#lib/live-boxes.ts';
	import { errorMessage } from '#lib/remote-calls.ts';
	import {
		getIdentityNames,
		getIndividualKinds,
		getSighting,
		nameSightings,
		unnameSightings
	} from '#lib/remote/identities.remote.ts';
	import ReadPictures from './read-pictures.svelte';
	import SightingPicture from './sighting-picture.svelte';

	let {
		identity = $bindable()
	}: {
		/** Who to name, of a live box or a recording; the dialog is open while there is one. */
		identity: LiveIdentity | null;
	} = $props();
	const listId = $props.id();
	let name = $state('');
	let saving = $state(false);
	let message = $state('');
	// Asked whether it is the one it looks most like, until a person says no.
	let declined = $state(false);
	const asked = $derived(identity?.name === null ? identityGuess(identity) : undefined);
	const guess = $derived(declined ? undefined : asked);
	const others = $derived(
		identity?.candidates.filter(({ name }) => name !== asked && name !== identity?.name) ?? []
	);

	$effect(() => {
		void identity;
		name = '';
		message = '';
		declined = false;
	});

	/** Gives the individual a name, or takes it off with `null`. */
	async function save(given: string | null, confirmed = false) {
		if (!identity) return;
		saving = true;
		message = '';
		const which = { kind: identity.kind, sightings: [identity.sighting] };
		try {
			if (given === null) await unnameSightings(which);
			else await nameSightings({ ...which, name: given, confirmed });
			identity = null;
			await refreshAll();
		} catch (cause) {
			message = errorMessage(cause, 'Could not save the name. Try again.');
		} finally {
			saving = false;
		}
	}
</script>

<Dialog.Root
	open={identity !== null}
	onOpenChange={(open) => {
		if (!open) identity = null;
	}}
>
	<Dialog.Content class="sm:max-w-lg">
		{#if identity}
			{const { kind } = $derived(identity)}
			<Dialog.Header>
				<Dialog.Title>
					{guess ? wordsFor(kind).isIt(guess) : wordsFor(kind).who}
				</Dialog.Title>
				<Dialog.Description>
					{#if identity.name !== null}
						Shown as {identity.name}. Enter another name or number if that is wrong.
					{:else if identity.candidates.length}
						Looks most like {identity.candidates[0].name}, but not enough to be sure.
					{:else if (await getIndividualKinds()).find(({ id }) => id === kind)?.recognised}
						Give it a name or number; the camera then recognises it.
					{:else}
						Give it a name or number.
					{/if}
				</Dialog.Description>
			</Dialog.Header>
			{#snippet controls(canRemove: boolean)}
				{#if guess}
					<div class="flex flex-col gap-2">
						<div class="flex gap-2">
							<Button disabled={saving} onclick={() => save(guess, true)}>
								{saving ? 'Saving…' : 'Yes'}
							</Button>
							<Button variant="outline" disabled={saving} onclick={() => (declined = true)}>
								No
							</Button>
						</div>
						{#if message}<p role="alert" class="text-sm text-danger-foreground">{message}</p>{/if}
					</div>
				{:else}
					<datalist id={listId}>
						{#each getIdentityNames(kind).current as item (item)}
							<option value={item}></option>
						{/each}
					</datalist>
					<form
						class="flex flex-col gap-2"
						onsubmit={(event) => {
							event.preventDefault();
							void save(name);
						}}
					>
						<label for="live-name" class="text-sm font-medium">Name or number</label>
						<div class="flex flex-wrap gap-2">
							<Input
								id="live-name"
								bind:value={name}
								list={listId}
								maxlength={40}
								autocomplete="off"
								required
								class="max-w-48"
							/>
							<Button type="submit" disabled={saving}>{saving ? 'Saving…' : 'Save'}</Button>
							{#if canRemove}
								<Button type="button" variant="ghost" disabled={saving} onclick={() => save(null)}>
									Remove name
								</Button>
							{/if}
						</div>
						{#if others.length}
							<div class="flex flex-wrap items-center gap-2">
								<span class="text-xs text-muted-foreground">Looks most like</span>
								{#each others as candidate (candidate.name)}
									<Button
										type="button"
										size="sm"
										variant="outline"
										onclick={() => (name = candidate.name)}
									>
										{candidate.name}
									</Button>
								{/each}
							</div>
						{/if}
						{#if message}<p role="alert" class="text-sm text-danger-foreground">{message}</p>{/if}
					</form>
				{/if}
			{/snippet}
			{const { current: sighting, ready } = $derived(getSighting({ kind, id: identity.sighting }))}
			{#if sighting}
				<ul class="grid grid-cols-4 gap-2">
					{#each { length: sighting.crops }, index (index)}
						<li class="relative aspect-square overflow-hidden rounded-lg bg-media">
							<SightingPicture {sighting} {index} />
						</li>
					{/each}
				</ul>
				{const read = $derived(sighting.reads.find(({ name }) => name === identity?.name))}
				{#if read}
					<ReadPictures {sighting} {read} />
					<p class="text-xs text-muted-foreground">This name was read from this picture.</p>
				{/if}
			{:else if ready}
				<p class="text-sm text-muted-foreground">
					Its pictures were removed. Wait for the box to show it again.
				</p>
			{/if}
			{@render controls(Boolean(sighting?.name))}
		{/if}
	</Dialog.Content>
</Dialog.Root>
