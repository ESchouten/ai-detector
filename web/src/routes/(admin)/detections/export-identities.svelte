<script lang="ts">
	import { resolve } from '$app/paths';
	import { Download } from '@lucide/svelte';
	import { Button, buttonVariants } from '$lib/components/ui/button';
	import * as Dialog from '$lib/components/ui/dialog';
	import { plural } from '$lib/format';
	import { getIdentityExportCount } from '$lib/remote/identities.remote';

	// The page's Export button while it lists the identities and not a category's recordings.
	let open = $state(false);
	const pictures = $derived(open ? getIdentityExportCount() : null);
</script>

<Dialog.Root bind:open>
	<Dialog.Trigger class={buttonVariants({ variant: 'outline' })}>
		<Download data-icon="inline-start" aria-hidden="true" />Export
	</Dialog.Trigger>
	<Dialog.Content>
		<Dialog.Header>
			<Dialog.Title>Export identities</Dialog.Title>
			<Dialog.Description>
				Download the pictures of every named identity in one ZIP to share for model improvement.
				Names and numbers stay here: each identity gets a code.
			</Dialog.Description>
		</Dialog.Header>
		{#await pictures then total}
			<p role="status" class="text-sm text-muted-foreground">
				{total
					? plural(total, ['# picture selected.', '# pictures selected.'])
					: 'No identities named yet.'}
			</p>
			<Dialog.Footer>
				<Button
					href={resolve('/identities/export')}
					download
					data-sveltekit-reload
					disabled={!total}
				>
					<Download data-icon="inline-start" aria-hidden="true" />Download ZIP
				</Button>
			</Dialog.Footer>
		{/await}
	</Dialog.Content>
</Dialog.Root>
