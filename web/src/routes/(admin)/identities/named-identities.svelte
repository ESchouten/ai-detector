<script lang="ts">
	import { page } from '$app/state';
	import { resolve } from '$app/paths';
	import { X } from '@lucide/svelte';
	import { Button } from '#lib/components/ui/button/index.ts';
	import { Input } from '#lib/components/ui/input/index.ts';
	import ConfirmRemove from '#lib/components/confirm-remove.svelte';
	import Pill from '#lib/components/pill.svelte';
	import SightingPicture from '#lib/components/sighting-picture.svelte';
	import { plural, recentMoment } from '#lib/format.ts';
	import type { NamedIndividual, SeenAcross } from '#lib/individuals.ts';
	import { wordsFor } from '#lib/kinds.ts';
	import { nameSightings, removeIdentity, unnameSightings } from '#lib/remote/identities.remote.ts';
	import IdentityFacts from './identity-facts.svelte';
	import RenameIdentityDialog from './rename-identity-dialog.svelte';

	let {
		kind,
		named,
		seen,
		saving,
		change
	}: {
		kind: string;
		named: NamedIndividual[];
		seen: SeenAcross;
		saving: boolean;
		change: (save: () => Promise<unknown>) => Promise<void>;
	} = $props();

	let search = $state('');
	const found = $derived(
		named.filter(({ name }) => name.toLowerCase().includes(search.trim().toLowerCase()))
	);
	const open = $state<Record<string, boolean>>({});
	let renaming = $state<NamedIndividual>();
</script>

<section class="flex flex-col gap-3" aria-labelledby="identities-named">
	<h2 id="identities-named" class="text-base font-semibold">
		{wordsFor(page.data.kinds, kind).named}
	</h2>
	{#if named.length}
		{#if named.length >= 6}
			<Input
				type="search"
				bind:value={search}
				placeholder="Find by name or number"
				aria-label="Find by name or number"
			/>
		{/if}
		{#if found.length}
			<ul class="panel divide-y">
				{#each found as identity (identity.name)}
					{const here = $derived(seen.cameras.find(({ names }) => names.includes(identity.name)))}
					{const last = $derived(seen.last[identity.name])}
					<li>
						<details class="group" bind:open={open[identity.name]}>
							<summary
								class="flex cursor-pointer list-none items-center justify-between gap-4 px-4 py-3.5"
							>
								<span class="flex flex-wrap items-center gap-2 text-sm font-medium">
									<span>{identity.name}</span>
									{#if here}
										<Pill tone="ok">On {here.name} now</Pill>
									{/if}
								</span>
								<span class="flex flex-wrap justify-end gap-x-1 text-sm text-muted-foreground">
									{#if !here && last}
										<span>{last.camera}, {recentMoment(last.seen)}</span>
										<span>·</span>
									{/if}
									<span>{plural(identity.ids.length, ['# sighting', '# sightings'])}</span>
									<span>·</span>
									<span>{plural(identity.days, ['# day', '# days'])}</span>
								</span>
							</summary>
							<!-- With hundreds of names, what is closed takes most of the page. -->
							{#if open[identity.name]}
								<ul class="flex flex-wrap gap-2 px-4 pb-4">
									{#each identity.shown as sighting (sighting.id)}
										<li class="relative size-24 overflow-hidden rounded-lg bg-media">
											<SightingPicture {sighting} loading="lazy" />

											<button
												type="button"
												disabled={saving}
												aria-label={`Not ${identity.name}: remove the name from this picture`}
												class="absolute top-1 right-1 flex size-7 items-center justify-center rounded-full bg-black/65 text-white outline-none hover:bg-black/80 focus-visible:ring-[3px] focus-visible:ring-ring/60"
												onclick={() =>
													change(() => unnameSightings({ kind, sightings: [sighting.id] }))}
											>
												<X class="size-4" aria-hidden="true" />
											</button>
										</li>
									{/each}
								</ul>

								<IdentityFacts {kind} name={identity.name} />

								<div class="flex flex-wrap gap-2 px-4 pb-4">
									<Button
										variant="outline"
										size="sm"
										href={resolve(
											`detections?individual=${encodeURIComponent(identity.name)}&kind=${kind}`
										)}
									>
										Recordings
									</Button>

									{#if !identity.provided}
										<Button
											variant="outline"
											size="sm"
											disabled={saving}
											onclick={() => (renaming = identity)}
										>
											Rename…
										</Button>
									{/if}
								</div>
								<div class="px-4 pb-4">
									<ConfirmRemove
										trigger="Delete…"
										title={`Delete ${identity.name}?`}
										description="Its name and all its pictures are deleted for good. When it is named again, by you or an identity provider, it starts anew."
										keep="Keep"
										confirm="Delete"
										disabled={saving}
										onConfirm={() => change(() => removeIdentity({ kind, name: identity.name }))}
									/>
								</div>
							{/if}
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
			disabled={saving}
			onConfirm={() => change(() => removeIdentity({ kind, name: null }))}
		/>
	{:else}
		<p class="text-sm text-muted-foreground">No names yet.</p>
	{/if}
</section>

<RenameIdentityDialog
	bind:identity={renaming}
	names={named.map(({ name }) => name)}
	{saving}
	onRename={({ ids }, name) =>
		change(() => nameSightings({ kind, sightings: ids, name, confirmed: false }))}
/>
