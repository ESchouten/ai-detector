<script lang="ts">
	import { enhance } from '$app/forms';
	import { resolve } from '$app/paths';
	import { X } from '@lucide/svelte';
	import { Button } from '$lib/components/ui/button';
	import { Input } from '$lib/components/ui/input';
	import ConfirmRemove from '$lib/components/confirm-remove.svelte';
	import Pill from '$lib/components/pill.svelte';
	import SightingPicture from '$lib/components/sighting-picture.svelte';
	import { plural, recentMoment } from '$lib/format';
	import type { NamedIndividual, SeenAcross } from '$lib/individuals';

	let {
		named,
		activeByName,
		lastSeen,
		removing,
		onRename,
		onRemove
	}: {
		named: NamedIndividual[];
		activeByName: Record<string, string>;
		lastSeen: SeenAcross['last'];
		removing: boolean;
		onRename: (name: string) => void;
		onRemove: (name: string | null) => void;
	} = $props();

	let search = $state('');
	const filteredNamed = $derived.by(() => {
		const query = search.trim().toLowerCase();
		if (!query) return named;
		return named.filter((identity) => identity.name.toLowerCase().includes(query));
	});
</script>

<section class="flex flex-col gap-3" aria-labelledby="identities-named">
	<h2 id="identities-named" class="text-base font-semibold">Named identities</h2>
	{#if named.length}
		{#if named.length >= 6}
			<Input
				type="search"
				bind:value={search}
				placeholder="Find by name or number"
				aria-label="Find by name or number"
			/>
		{/if}
		{#if filteredNamed.length}
			<ul class="panel divide-y">
				{#each filteredNamed as identity (identity.name)}
					{@const activeCamera = activeByName[identity.name]}
					{@const last = lastSeen[identity.name]}
					<li>
						<details class="group">
							<summary
								class="flex cursor-pointer list-none items-center justify-between gap-4 px-4 py-3.5"
							>
								<span class="flex flex-wrap items-center gap-2 text-sm font-medium">
									<span>{identity.name}</span>
									{#if activeCamera}
										<Pill tone="ok">On {activeCamera} now</Pill>
									{/if}
								</span>
								<span class="flex flex-wrap justify-end gap-x-1 text-sm text-muted-foreground">
									{#if !activeCamera && last}
										<span>{last.cameraLabel}, {recentMoment(last.seen)}</span>
										<span>·</span>
									{/if}
									<span>{plural(identity.ids.length, ['# sighting', '# sightings'])}</span>
									<span>·</span>
									<span>{plural(identity.days, ['# day', '# days'])}</span>
								</span>
							</summary>
							<ul class="flex flex-wrap gap-2 px-4 pb-4">
								{#each identity.shown as sighting (sighting.id)}
									<li class="relative size-24 overflow-hidden rounded-lg bg-media">
										<SightingPicture {sighting} loading="lazy" />
										<form
											method="POST"
											action="?/unname"
											use:enhance
											class="absolute top-1 right-1"
										>
											<input type="hidden" name="sighting" value={sighting.id} />
											<button
												type="submit"
												aria-label={`Not ${identity.name}: remove the name from this picture`}
												class="flex size-7 items-center justify-center rounded-full bg-black/65 text-white outline-none hover:bg-black/80 focus-visible:ring-[3px] focus-visible:ring-ring/60"
											>
												<X class="size-4" aria-hidden="true" />
											</button>
										</form>
									</li>
								{/each}
							</ul>
							<div class="flex flex-wrap gap-2 px-4 pb-4">
								<Button
									variant="outline"
									size="sm"
									href={resolve(`/detections?individual=${encodeURIComponent(identity.name)}`)}
								>
									Recordings
								</Button>
								{#if !identity.provided}
									<Button
										type="button"
										variant="outline"
										size="sm"
										disabled={removing}
										onclick={() => onRename(identity.name)}
									>
										Rename…
									</Button>
								{/if}
								<ConfirmRemove
									trigger="Delete…"
									title={`Delete ${identity.name}?`}
									description="Its name and all its pictures are deleted for good. When it is named again, by you or an identity provider, it starts anew."
									keep="Keep"
									confirm="Delete"
									disabled={removing}
									onConfirm={() => onRemove(identity.name)}
								/>
							</div>
						</details>
					</li>
				{/each}
			</ul>
		{:else}
			<p class="text-sm text-muted-foreground">No matching identities.</p>
		{/if}
		<ConfirmRemove
			trigger="Delete all identities…"
			title="Delete all identities?"
			description="Every name and all pictures kept under the names are deleted for good. Whoever is named again, by you or an identity provider, starts anew."
			keep="Keep"
			confirm="Delete all"
			disabled={removing}
			onConfirm={() => onRemove(null)}
		/>
	{:else}
		<p class="text-sm text-muted-foreground">No identities named yet.</p>
	{/if}
</section>
