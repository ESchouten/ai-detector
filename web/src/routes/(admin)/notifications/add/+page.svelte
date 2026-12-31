<script lang="ts">
	import { goto } from '$app/navigation';
	import { resolve } from '$app/paths';
	import { page } from '$app/state';
	import NotificationEditor from '#lib/components/notification-editor.svelte';
	import PageHeader from '#lib/components/page-header.svelte';
	import { getRecipients } from '#lib/remote/alerts.remote.ts';
	const id = $derived(page.url.searchParams.get('id'));
	const recipients = $derived(await getRecipients());
	const saved = $derived(recipients.find((recipient) => recipient.id === id));
	const back = { href: resolve('notifications'), label: 'Alerts' };
	const done = () => void goto(resolve('notifications'));
</script>

<section class="page-narrow">
	{#if id && !saved}
		<PageHeader {back} title="Recipient not found" description="It may have been removed." />
	{:else}
		<PageHeader
			{back}
			title={saved ? saved.name : 'Connect alerts'}
			description={saved
				? 'Choose which detectors send alerts here, or connect it again.'
				: 'Connect a phone, group or channel in Telegram, then choose which detectors alert it.'}
		/>
		{#key id}
			<NotificationEditor initial={saved} onSaved={done} onCancel={done} />
		{/key}
	{/if}
</section>
