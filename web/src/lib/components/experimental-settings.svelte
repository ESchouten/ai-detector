<script lang="ts">
	import { goto, refreshAll } from '$app/navigation';
	import { resolve } from '$app/paths';
	import { page } from '$app/state';
	import * as AlertDialog from '#lib/components/ui/alert-dialog/index.ts';
	import { buttonVariants } from '#lib/components/ui/button/index.ts';
	import { Switch } from '#lib/components/ui/switch/index.ts';
	import ErrorAlert from '#lib/components/error-alert.svelte';
	import { Attempt } from '#lib/hooks/attempt.svelte.ts';
	import { wordsForAll } from '#lib/kinds.ts';
	import {
		getIdentityPresets,
		getIndividualKinds,
		turnOffIdentity
	} from '#lib/remote/identities.remote.ts';

	// Identities are on while a kind is followed. Turning them on is choosing whom and where, and
	// until then nothing else in the application speaks of them.
	const [kinds, { presets }] = $derived(
		await Promise.all([getIndividualKinds(), getIdentityPresets()])
	);
	const followed = $derived(kinds.filter(({ followed }) => followed));
	const words = $derived(
		wordsForAll(
			page.data.kinds,
			followed.length ? followed : presets.map(({ kind: id }) => ({ id }))
		)
	);
	const saving = new Attempt();
	let asking = $state(false);

	const turnOff = () =>
		saving.run(async () => {
			for (const { id } of followed) await turnOffIdentity(id);
			await refreshAll();
		}, 'Could not save settings.');
</script>

{#if followed.length || presets.length}
	<section class="flex flex-col gap-3" aria-labelledby="settings-experimental">
		<div class="flex flex-col gap-1">
			<h2 id="settings-experimental" class="text-base font-semibold">Experimental</h2>
			<p class="text-sm text-muted-foreground">
				Still being tried out: it can make mistakes, and how it works can change.
			</p>
		</div>
		<div class="panel flex items-center justify-between gap-6 px-4 py-3.5">
			<div class="flex min-w-0 flex-col">
				<label for="experimental-identities" class="text-sm font-medium">{words.turnOn}</label>
				<p class="text-sm text-muted-foreground">{words.about}</p>
			</div>
			<Switch
				id="experimental-identities"
				bind:checked={
					() => followed.length > 0,
					(on) => {
						if (on) void goto(resolve('identities/setup'));
						else asking = true;
					}
				}
				disabled={saving.pending}
			/>
		</div>
		<ErrorAlert title="Settings need attention" message={saving.error} />
	</section>
{/if}

<AlertDialog.Root bind:open={asking}>
	<AlertDialog.Content>
		<AlertDialog.Header>
			<AlertDialog.Title>Turn identities off?</AlertDialog.Title>
			<AlertDialog.Description>
				Individuals are no longer followed or named. The names and pictures you have, and the
				connection to an identity provider, are kept.
			</AlertDialog.Description>
		</AlertDialog.Header>
		<AlertDialog.Footer>
			<AlertDialog.Cancel type="button">Keep identities on</AlertDialog.Cancel>
			<AlertDialog.Action
				type="button"
				class={buttonVariants({ variant: 'destructive' })}
				onclick={() => {
					asking = false;
					void turnOff();
				}}
			>
				Turn off
			</AlertDialog.Action>
		</AlertDialog.Footer>
	</AlertDialog.Content>
</AlertDialog.Root>
