<script lang="ts">
	import { Button } from '#lib/components/ui/button/index.ts';
	import SightingPicture from '#lib/components/sighting-picture.svelte';
	import { recentMoment } from '#lib/format.ts';
	import type { NamedIndividual, SeenAcross } from '#lib/individuals.ts';
	import { nameSightings, unnameSightings } from '#lib/remote/identities.remote.ts';

	let {
		kind,
		suspects,
		named,
		saving,
		change
	}: {
		kind: string;
		suspects: SeenAcross['suspects'];
		named: NamedIndividual[];
		saving: boolean;
		change: (save: () => Promise<unknown>) => Promise<void>;
	} = $props();

	/** A picture of the one it looks like, to compare it with. */
	function pictured(name: string) {
		return named
			.find((individual) => individual.name === name)
			?.shown.find(({ id }) => !suspects.some(({ sighting }) => sighting.id === id));
	}
</script>

<section class="flex flex-col gap-3" aria-labelledby="identities-suspects">
	<div class="flex flex-col gap-1">
		<h2 id="identities-suspects" class="text-base font-semibold">Check these names</h2>
		<p class="text-sm text-muted-foreground">These automatic names look like another individual.</p>
	</div>
	<ul class="flex flex-col gap-3">
		{#each suspects as { sighting, given, suggested } (sighting.id)}
			{const other = $derived(pictured(suggested))}
			{const name = $derived((chosen: string) =>
				change(() =>
					nameSightings({ kind, sightings: [sighting.id], name: chosen, confirmed: false })
				)
			)}
			<li class="panel flex flex-col gap-3 p-4">
				<div class="flex flex-wrap items-start gap-3">
					{#each [{ picture: sighting, called: given }, { picture: other, called: suggested }] as { picture, called } (called)}
						{#if picture}
							<div class="flex flex-col gap-1">
								<div class="relative size-24 overflow-hidden rounded-lg bg-media">
									<SightingPicture sighting={picture} loading="lazy" />
								</div>
								<span class="text-xs text-muted-foreground">{called}</span>
							</div>
						{/if}
					{/each}
					<div class="flex min-w-0 flex-1 basis-48 flex-col gap-1">
						<p class="text-sm font-medium">
							Named {given} automatically, looks like {suggested}.
						</p>
						<p class="text-xs text-muted-foreground">{recentMoment(sighting.seen)}</p>
					</div>
				</div>
				<div class="flex flex-wrap gap-2">
					<Button size="sm" disabled={saving} onclick={() => name(suggested)}>
						Change to {suggested}
					</Button>
					<Button variant="outline" size="sm" disabled={saving} onclick={() => name(given)}>
						Keep as {given}
					</Button>
					<Button
						variant="ghost"
						size="sm"
						disabled={saving}
						onclick={() => change(() => unnameSightings({ kind, sightings: [sighting.id] }))}
					>
						Remove name
					</Button>
				</div>
			</li>
		{/each}
	</ul>
</section>
