# Mail sorter: user guide

Mail sorter reads your new Gmail and sorts each email into one of five groups:

| Group | What goes there |
|---|---|
| 🚫 Spam | Unwanted email, scams and fraud |
| 💰 Finance | Money: bills, payments, banks |
| 💼 Work | Work or study |
| 🛠️ Support | Help desks, accounts, technical messages |
| 📁 Other | Everything else |

It runs only on this computer. In your Gmail it only adds labels, and only when you ask: it never
moves, deletes, sends or marks anything as read.

## Opening it

1. Open a terminal in the project folder (with its environment active, as the installation left it).
2. Run `python -m streamlit run src/panel/app.py`.
3. The first time only, it may ask for an email address: just press Enter.
4. Your web browser opens the page. If it does not, open <http://localhost:8501>.

Keep the terminal open while you use the page; press Ctrl+C in it to close the panel.

## Account

Your account is chosen in the left bar.

First time? The page asks for a short name for your account (for example `ana`). Press
**Connect with Google**: a Google window opens, sign in and allow access. You only do this once.
To add another account later, choose **➕ Add an account** in the left bar.

## The main page

- **🔄 Check for new email** downloads your unread email and sorts it.
- **🔁 Sort everything again** sorts all your email again, for example after updating the model or
  changing the settings. Your answers are kept.
- **🏷️ Apply labels in Gmail** puts each email under a *Mail sorter* label in Gmail (for example
  *Mail sorter/Work*). Emails that need review wait until you choose their group. If you later move an
  email to another group, its label in Gmail changes too.

Below, cards show how many emails were sorted (and how many are not sorted yet), how many need your
review, how many you checked, how often it was right on those and how many are labelled in Gmail, and a
chart shows your email by group.

## 📥 All email

Every sorted email, with when it arrived, its group, how sure it was and its status: ✅ **Sorted**,
⚠️ **Needs review** or 👤 **Checked by you**. Click the groups above the list to show or hide them,
choose what to show (everything, emails that need review, emails you checked, or those where the model
was wrong), or type in the search box to find a sender or subject. **Show the model's details** adds
its own guess, the spam probability and which model sorted each email.

**Wrong group?** Click the email, then click the right group. That's all.

## ⚠️ Needs review

Emails it was not sure enough to sort on its own, one at a time, the least sure first. Its best guess is
highlighted: click it if it is right, or click the right group. **Skip** leaves it for later.

## 🎓 Teach the model (optional)

Sorting gets better when you show it a few examples.

1. Read the email shown (**Show text** opens it).
2. Press the group it belongs to, or **Skip** if you are not sure. The next email appears.
3. After a good number of answers, update it in the **📈 Model** tab.

## 📈 Model

How many answers you have given in all your accounts, when the model was last updated, and a button to
**Update the model with my answers** (it takes a few minutes). After updating, press
**🔁 Sort everything again** so the email you already have is sorted with what it learned. A table
compares the original model with the updated one on emails kept aside for testing, and the full reports
can be opened below it.

## ⚙️ Settings (left bar)

- **Use the model updated with your answers**: on by default once it exists; switch off to use the
  original one.
- **How sure it must be to sort on its own**: below this, emails wait in **Needs review**. Higher means
  more emails to review but fewer mistakes.
- **Also download emails I have already read**, with **At most this many each time**: by default only
  unread email is downloaded.

## 🗑️ Delete my data

In the left bar. Deletes everything stored on this computer for your account: emails, answers and results. Type the
account name and press **Delete everything**. The *Mail sorter* labels already in your Gmail stay
there; you can remove them in Gmail if you wish.

To also remove the app's access to your Google account, go to
<https://myaccount.google.com/connections>.
