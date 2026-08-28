"""Script to generate a rich, realistic synthetic and curated dataset of phishing and safe emails."""

import os
import random
import pandas as pd

def generate_dataset(output_path: str = "data/emails.csv", seed: int = 42) -> pd.DataFrame:
    random.seed(seed)
    
    # -------------------- PHISHING EMAIL TEMPLATES & SAMPLES --------------------
    phishing_samples = [
        # Banking & Account Takeover
        "URGENT: Your Wells Fargo account has been temporarily locked due to 3 suspicious login attempts. Verify your identity immediately at http://192.168.1.50/wells-security or your funds will be frozen within 24 hours.",
        "Security Alert: Chase Bank Online Access Suspended. We detected unauthorized transactions from an unrecognized IP address. Click here to confirm your details: http://chase-security-update.top/login.php",
        "Bank of America Notice: Action Required! Your debit card has been placed on hold. Please update your billing information immediately at http://bit.ly/boa-verify-card to avoid permanent card deactivation.",
        "PayPal Warning: Unusual activity on your account. A payment of $499.00 USD to CryptoWorld Ltd was initiated. If this was not you, cancel the transaction immediately: http://paypal-dispute-resolution.xyz/auth",
        "CitiBank Alert: Final Warning regarding your credit card. Failure to verify your account within 12 hours will lead to account termination. Login here: http://citi-banking-auth.click/verify",
        "Barclays Online Banking: We need to verify your phone number and security questions. Please follow this link: http://barclays-security-portal.work/login",
        "HSBC Security Department: Immediate action required! Your wire transfer of $12,500 is pending verification. Confirm authorization at http://hsbc-wire-confirm.top",
        "PNC Alert: Your online banking session was logged in from Russia. If unauthorized, secure your account now: http://194.67.210.15/pnc/secure",
        "USAA Member Notification: Security certificate expired. Reactivate your military banking account at http://usaa-military-auth.loan/update",
        "Capital One: Fraud detection triggered. Please confirm your SSN and card PIN: http://tinyurl.com/cap1-fraud-alert",
        
        # Tech & Cloud Account Credential Harvesting
        "Microsoft 365: Your password will expire in 2 hours. Keep your current password and prevent email interruption by logging in here: http://office365-password-portal.xyz/login",
        "Google Workspace Alert: Unauthorized sign-in prevented from Moscow, Russia. Review recent security activity and verify your password: http://bit.ly/google-security-action",
        "Apple ID Locked: Your iCloud account has been suspended for security reasons. Confirm your billing details and Apple ID password at http://appleid-security-team.click/verify",
        "Netflix Billing Error: We were unable to process your monthly subscription payment of $19.99. Update your payment method within 24 hours to keep streaming: http://netflix-billing-update.top/card",
        "Amazon Alert: Your Prime membership has been suspended due to an invalid billing address. Click below to verify your payment card: http://amazon-customer-service.work/auth",
        "Dropbox Notice: Your cloud storage is full and incoming files are being deleted. Upgrade and verify your account here: http://dropbox-sync-storage.xyz/login",
        "Adobe Creative Cloud: Your payment failed. Reactivate Photoshop and Illustrator now by updating your credit card details: http://adobe-cc-billing.top/pay",
        "DocuSign: You have received an urgent document for signature regarding 'CONFIDENTIAL_ACQUISITION_AGREEMENT.pdf'. Review and sign now: http://docusign-secure-viewer.click/doc/88219",
        "Zoom Notification: You missed an urgent recorded meeting from HR Management. Listen to voicemail recording here: http://zoom-recording-portal.xyz/play",
        "Slack Security: Multiple failed two-factor authentication attempts detected. Re-authenticate your corporate workspace: http://tinyurl.com/slack-workspace-auth",
        
        # Urgent HR, Corporate & Payroll Phishing
        "HR Department: Mandatory Employee Handbook & Compensation Review 2026. All employees must sign within 48 hours or forfeit bonus: http://internal-hr-portal.top/employee-review",
        "Payroll Alert: Your direct deposit for this month failed due to routing discrepancy. Update your bank account details before 5 PM today: http://payroll-direct-deposit.xyz/update",
        "IT Support Helpdesk: Mandatory VPN security upgrade required immediately. Download the security certificate patch from http://192.241.140.23/it-patch.exe",
        "CEO Urgent Request: Are you available right now? I am in a board meeting and need you to urgently purchase 5 x $200 Apple Gift Cards for our VIP clients. Send codes directly to this email.",
        "Company Executive Notice: Confidential Wire Transfer Request. Please process immediate payment of $48,500 to our external legal counsel. Details in link: http://bit.ly/exec-wire-doc",
        "Healthcare Benefits Portal: Open enrollment ends today! Confirm your medical insurance and submit dependent SSN numbers at http://benefits-enrollment-portal.work",
        "IT Service Desk: Your mailbox has exceeded storage limit of 50GB. 14 incoming emails are pending. Click here to increase mailbox quota: http://webmail-quota-upgrade.click/quota",
        "Workplace COVID / Health Protocol Update: Fill out mandatory health verification form immediately: http://tinyurl.com/workplace-health-form",
        
        # Fake Invoices, Deliveries & E-Commerce
        "Geek Squad Protection: Your auto-renewal of $399.99 has been charged to your credit card. If you did not authorize this charge, call our fraud department or cancel here: http://geeksquad-billing-cancel.xyz",
        "Norton LifeLock: Invoice #NL-884920 for $449.00 paid successfully. To dispute this charge, click here: http://norton-antivirus-support.top/dispute",
        "McAfee Total Protection: Renewal successful. Deducted $299.99 from your PayPal. Contact support immediately if this is an error: http://mcafee-subscription-center.click",
        "FedEx Express: Delivery attempt failed for parcel tracking #FX-9948210. You must pay $2.50 redelivery fee to receive package: http://fedex-parcel-redelivery.xyz/track",
        "DHL Express: Your shipment is on hold at customs. Provide shipping address confirmation and clearance fee: http://dhl-customs-clearance.work/shipment",
        "UPS Tracking: We were unable to deliver your package because address was incomplete. Confirm your address here: http://bit.ly/ups-address-confirm",
        "USPS Notice: Package US951490192 is held at local depot. Reschedule delivery before item is returned to sender: http://usps-depot-redelivery.top",
        
        # Crypto, Lottery, Wealth & Advance Fee Fraud
        "URGENT CLAIM: You have been selected as the winner of $1,500,000.00 in the International Global Lottery! Send your full name, address, and processing fee of $250 to claim funds.",
        "Binance Security: Claim your 2.5 ETH ($7,500) community airdrop! Connect your MetaMask or Ledger wallet now at http://binance-airdrop-rewards.xyz/claim",
        "Coinbase Support: Suspicious withdrawal of 1.45 BTC initiated to unknown address. Cancel withdrawal immediately: http://coinbase-auth-protect.top/cancel",
        "Metamask Alert: Your decentralized wallet must be migrated to Web3 Security Standard v2. Failure to do so will result in lost assets. Enter seed phrase: http://metamask-sync-v2.click",
        "Trust Wallet: Action required! Backup your 12-word recovery phrase to prevent wallet freeze: http://trustwallet-security-update.work/backup",
        "Official Notification from Federal Reserve / IMF: You are eligible for compensation grant of $2,800,000.00 USD. Contact agent with your bank details immediately.",
        "Attn: Dear Beneficiary, I am Barrister Williams representing deceased client with $10.5M unclaimed deposit. Reply with your passport and bank details for 50% split.",
        "Tax Refund Alert: IRS Internal Revenue Service: You have an unclaimed tax refund of $1,420.50. Submit your SSN and direct deposit info at http://irs-gov-refund-portal.top",
        
        # Extortion, Threat & Blackmail Phishing
        "I have recorded you through your webcam when you visited adult websites. I know your password. If you do not send $1,200 in Bitcoin to wallet bc1qxy2kgdygjrsqtzq2n0yrf2493p83kkfjhx0wlh within 48 hours, I will send the video to all your email and Facebook contacts.",
        "FINAL WARNING: Your computer has been infected with Trojan spyware. All your passwords and browser history have been downloaded. Transfer $800 to BTC address immediately.",
        "Court Subpoena Notice: You are summoned to appear as a witness in Federal Court. Download case evidence docket here: http://court-dockets-federal.xyz/case-3921.zip"
    ]
    
    # -------------------- LEGITIMATE / SAFE EMAIL SAMPLES --------------------
    safe_samples = [
        # Work & Team Collaboration
        "Hi team, attached is the revised roadmap for Q3 product sprint. Please review the updated milestones and let me know if you have any feedback before tomorrow's standup.",
        "Good morning everyone! Quick reminder that our bi-weekly engineering sync is moved from 2 PM to 3:30 PM today in Conference Room B. See you all there.",
        "Hi Alex, I finished reviewing your pull request for the authentication service refactoring. Left a few minor comments on GitHub regarding error handling. Great work overall!",
        "Hello all, please find the meeting minutes from our client presentation this morning. Key takeaways include moving deployment target to next Friday and refining UI widgets.",
        "Hey team, don't forget to submit your weekly timesheets and sprint retrospective points by end of day today. Have a wonderful weekend ahead!",
        "Hi Sarah, following up on our discussion yesterday regarding database indexing. I ran some performance benchmarks and found that adding a composite index reduced query latency by 45%.",
        "Project Update: The staging environment has been successfully updated with release v2.4.0. Please test your respective modules and report any regressions in Jira.",
        "Hi team, we're planning a team lunch next Thursday to celebrate shipping the new dashboard feature! Let me know if you have any dietary restrictions or preferences.",
        "Hi David, could you please share the slide deck from the marketing strategy workshop? The sales team would like to review the customer persona analysis.",
        "Morning everyone, just a heads up that our cloud infrastructure provider has scheduled routine maintenance tonight between 2:00 AM and 4:00 AM UTC. No downtime is expected.",
        
        # Transactional & Routine Notifications (Legitimate)
        "Amazon.com Order Confirmation: Thank you for your order #114-8920194-2849102. Your item 'Wireless Ergonomic Keyboard' has been shipped and is arriving on Tuesday. Track in your Amazon app.",
        "Your Uber Receipt: Thanks for riding with us! Total: $24.50. Pickup at 4th Ave, Drop-off at Airport Terminal 2. View full breakdown in your Uber app.",
        "GitHub Notification: Dependabot created a pull request in your repository: Bump scikit-learn from 1.3.0 to 1.4.0. Review changes at https://github.com/myuser/project/pull/42",
        "Spotify Subscription: Your monthly Spotify Premium receipt for $10.99 is ready. Payment method: Visa ending in 4192. Thank you for listening with us.",
        "Delta Air Lines: Your e-ticket and boarding pass for Flight DL 1842 from JFK to SFO is confirmed. Seat 14B. Check in online or via the Fly Delta app.",
        "Google Calendar: Reminder - Design Review with UX Team tomorrow at 10:00 AM - 10:45 AM. Google Meet link: https://meet.google.com/abc-defg-hij",
        "Slack Notification: You have 3 unread messages in #dev-announcements from Emily Chen and Mark Taylor.",
        "LinkedIn Job Alert: 5 new software engineer positions matching your preferences were posted in the Seattle area.",
        "Apple Store Receipt: Order W829104820 - AppleCare+ for MacBook Pro. Total: $149.00. Tax invoice has been archived to your Apple ID.",
        "Atlassian Jira: Issue PROJ-412 has been transitioned from 'In Progress' to 'Code Review' by Jessica Wang.",
        
        # Newsletters, Tech Digest & Educational
        "Python Weekly Issue #640: A weekly newsletter containing articles, projects, and release notes about Python development, machine learning, and data science.",
        "Hacker News Digest: Top stories today include open source database internals, modern web performance best practices, and new developments in Rust compiler optimization.",
        "The Pragmatic Engineer: Architecture patterns for scaling distributed microservices and handling idempotency across event streams.",
        "Towards Data Science: How to effectively fine-tune decision trees and prevent overfitting when dealing with imbalanced datasets.",
        "Dev.to Daily: 10 essential command-line tools every software engineer should have in their workflow in 2026.",
        "Coursera Course Update: Your weekly learning progress in 'Applied Machine Learning with Scikit-learn'. You completed Module 3 with 98% grade!",
        
        # Personal & Casual Conversations
        "Hey Dave, are we still on for hiking this Saturday morning at Mount Rainier? Let me know what time you'd like to leave so we can beat the traffic.",
        "Hi Mom, just wanted to check in and see how you and Dad are doing. We're planning to visit next weekend for Sunday dinner! Love you!",
        "Hey everyone, here are the photos from our camping trip last weekend. It was so much fun sitting around the campfire and catching up. Let's do it again soon.",
        "Hi Rachel, thanks so much for lending me the science fiction novel! I finished reading it yesterday and loved the ending. I can drop it off at your place tomorrow.",
        "Hey Mike, do you have any good recommendations for a quiet coffee shop near downtown with decent Wi-Fi? Need a good place to work for a couple hours."
    ]
    
    # Let's synthesize additional varied permutations to create a comprehensive 600+ dataset
    # We will combine subjects, body templates, random domains, variations, and noise
    
    phishing_domains = [
        "account-verification.xyz", "secure-bank-login.top", "paypal-update-center.work",
        "chase-online-protect.click", "appleid-service.loan", "microsoft-365-pass.buzz",
        "netflix-reactivate.live", "fedex-tracking-portal.xyz", "dhl-parcel-customs.top",
        "irs-tax-refund-portal.xyz", "192.168.1.100/auth", "185.220.101.5/login",
        "tinyurl.com/urgent-auth", "bit.ly/secure-verify", "t.co/claim-bonus"
    ]
    
    phishing_subjects = [
        "URGENT: Your account has been suspended",
        "Action Required: Verify your billing information",
        "Security Alert: Unauthorized login attempt detected",
        "Final Notice: Overdue payment confirmation",
        "Immediate Action Required: Password expired",
        "Your delivery is on hold - update address",
        "Claim your $1,000 reward voucher now",
        "Payroll direct deposit update required",
        "Wire Transfer #98210 Authorization Request",
        "Your crypto wallet needs mandatory security upgrade"
    ]
    
    phishing_body_intros = [
        "Dear Customer, we recently detected suspicious activity on your account.",
        "Warning: Your account access will be terminated within 24 hours due to non-compliance.",
        "Attention user, an unauthorized transaction was initiated from an unknown device.",
        "Dear valued client, your monthly subscription renewal failed to process.",
        "Important security notification regarding your online banking services.",
        "You have received a confidential encrypted document that requires your immediate signature.",
        "Congratulations! You were selected as our lucky prize winner in the annual lottery."
    ]
    
    phishing_ctas = [
        "Please click the link below to verify your identity and unlock your account:",
        "Confirm your login credentials immediately at:",
        "Update your credit card and billing address before the deadline:",
        "Download the security attachment and follow instructions:",
        "Click here now to claim your refund and avoid penalties:",
        "Log in to the secure verification portal:"
    ]
    
    # Generate synthetic phishing emails
    synthetic_phish = []
    for _ in range(300):
        subj = random.choice(phishing_subjects)
        intro = random.choice(phishing_body_intros)
        cta = random.choice(phishing_ctas)
        domain = random.choice(phishing_domains)
        urgency = random.choice([
            "Failure to respond within 24 hours will result in permanent closure.",
            "Immediate action is required to prevent security compromise.",
            "This link will expire in 2 hours for your protection.",
            "Please act quickly to ensure no loss of services or funds.",
            "URGENT: Last warning before account deletion!"
        ])
        
        email_text = f"Subject: {subj}\n\n{intro}\n\n{cta}\nhttp://{domain}\n\n{urgency}\n\nThank you,\nSecurity Department"
        synthetic_phish.append(email_text)
        
    # Generate synthetic legitimate emails
    safe_subjects = [
        "Sprint Planning Agenda for Next Week",
        "Quick question regarding API documentation",
        "Meeting Recap & Next Steps - Q3 Deliverables",
        "Dinner plans this Friday night",
        "Pull Request #108: Refactor logging service",
        "Notes from product architecture workshop",
        "Your weekly team update and announcements",
        "Book recommendation and article summary",
        "Coffee meetup next Tuesday?",
        "Release notes for version 1.5.2 patch"
    ]
    
    safe_intros = [
        "Hi everyone, hope you're having a productive week.",
        "Hey team, just following up on the action items from our earlier sync.",
        "Hi there, wanted to share the benchmark metrics from today's test run.",
        "Hello, attached is the revised presentation for the customer demo.",
        "Good afternoon, please review the proposed schema changes when you have a moment.",
        "Hey friends, looking forward to catching up this weekend!"
    ]
    
    safe_bodies = [
        "The initial deployment went smoothly with zero errors reported in production logs. We will monitor the metrics over the next 48 hours.",
        "I updated the documentation in the repository wiki with instructions on how to set up local environment variables.",
        "Let's schedule a 20-minute Zoom call tomorrow morning to walk through the edge cases and finalize the design document.",
        "Everything looks good to merge from my side. The automated unit tests and integration tests all passed successfully.",
        "Thanks for organizing the lunch gathering yesterday! It was great catching up with everyone outside the office."
    ]
    
    synthetic_safe = []
    for _ in range(300):
        subj = random.choice(safe_subjects)
        intro = random.choice(safe_intros)
        body = random.choice(safe_bodies)
        closer = random.choice([
            "Best regards,\nAlex Miller\nSoftware Engineer",
            "Cheers,\nSarah\nProduct Manager",
            "Thanks,\nDavid\nEngineering Lead",
            "Talk soon,\nChris",
            "Have a great rest of your day!\nEmily"
        ])
        
        email_text = f"Subject: {subj}\n\n{intro}\n\n{body}\n\n{closer}"
        synthetic_safe.append(email_text)
        
    # Combine curated and synthetic samples
    all_phishing = phishing_samples + synthetic_phish
    all_safe = safe_samples + synthetic_safe
    
    df_phish = pd.DataFrame({"text": all_phishing, "label": "phishing"})
    df_safe = pd.DataFrame({"text": all_safe, "label": "safe"})
    
    df = pd.concat([df_phish, df_safe], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Dataset generated successfully at '{output_path}' with {len(df)} samples ({len(df_phish)} phishing, {len(df_safe)} safe).")
    return df

if __name__ == "__main__":
    generate_dataset("data/emails.csv")
