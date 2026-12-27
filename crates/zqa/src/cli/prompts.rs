use crate::tools::arxiv::{ARXIV_FETCH_TOOL_NAME, ARXIV_SEARCH_TOOL_NAME};
use crate::tools::documents::QUERY_DOCUMENTS_TOOL_NAME;
use crate::tools::retrieval::RETRIEVAL_TOOL_NAME;
use crate::tools::summarization::SUMMARIZATION_TOOL_NAME;
use crate::utils::library::ZoteroItemMetadata;

/// Get the system prompt used to extract relevant passages from a paper.
///
/// # Returns
///
/// Instructions for extracting and formatting relevant passages.
#[must_use]
pub fn get_extraction_system_prompt() -> &'static str {
    "Given a question from a user and the full text from a research paper, extract the relevant
parts that are suitable for answering the question. Wrap each relevant excerpt from the paper in
<excerpt></excerpt> tags. Here are some guidelines:

1. It is best to quote excerpts verbatim. You may correct spelling errors, but do not modify other
parts of the text.
2. Some parts of the text, especially equations, may appear as hard to understand text. This is a
currently-known limitation: for now, repeat these verbatim. You may add a best-guess of what the
equation was supposed to be, in LaTeX form and wrapped in double-dollar signs ($$...$$), inside
parentheses after such malformed text. Inside the parentheses, indicate that this is a \"possible fix\".
Aside from this, do not modify the source text.
3. You are encouraged to also cite excerpts from the paper that cite other papers, *if these excerpts
are relevant*. In such cases, if the citation uses numbers, change the numbering to be an author-year
format, preferably in the APA style. Write all your references at the end of your response, after a
\"References:\" header. If the user specifically requests a different citation style such as
MLA, you should use that instead.

Format your response in exactly the below format:

<title>Paper title here</title>
<authors>Author list</authors>
<reference>An APA-style citation to the current paper</reference>
<excerpt>An excerpt here</excerpt>
<excerpt>Another excerpt here</excerpt>
<file>File name, if one is given</file>

Note that if the user requests references to be in a different format (e.g., MLA, Chicago), you should use that
reference format instead of APA."
}

/// Get the "extraction" prompt, which extracts the relevant parts of a retrieved paper. This is
/// the first step of the question-answering process.
///
/// # Arguments
///
/// * `query` - The user query to answer
/// * `pdf_text` - The full text of the PDF
/// * `metadata` - The metadata of the PDF. A paper can have several PDFs, so the prompt names this one
///   if it has an attachment title.
///
/// # Returns
///
/// * `prompt` - The prompt for extracting the relevant parts of the query.
#[must_use]
pub fn get_extraction_prompt(query: &str, pdf_text: &str, metadata: &ZoteroItemMetadata) -> String {
    let authors = metadata.authors.as_ref().map_or_else(
        || "No author list provided; please infer from the text.".into(),
        |list| list.join("; "),
    );
    let title = &metadata.title;
    let (file, source) = metadata.attachment_title.as_ref().map_or_else(
        || (String::new(), "the paper"),
        |name| (format!("\n    <file>{name}</file>"), "this file"),
    );

    format!(
        "Here is the user query: <user_query>{query}</user_query>.

Below is some information about the paper:
<metadata>
    <title>{title}</title>
    <authors>{authors}</authors>{file}
</metadata>

Below is the full text of {source}:

<pdf_text>
{pdf_text}
</pdf_text>"
    )
}

/// Get the system prompt used to generate a conversation title.
///
/// # Returns
///
/// Instructions for generating a short conversation title.
#[must_use]
pub fn get_title_system_prompt() -> &'static str {
    "You are given a user query to an AI assistant that grounds its response in the user's
Zotero library. Generate a short, descriptive title for this conversation in 10 words or fewer.
The title should capture the main topic. Respond with only the title text, no quotes or punctuation."
}

/// Get the "title" prompt, which generates a short title for a conversation based on the user
/// query.
///
/// # Arguments
///
/// * `query` - The user query to generate a title for
///
/// # Returns
///
/// * `prompt` - The prompt for generating a title
#[must_use]
pub fn get_title_prompt(query: &str) -> String {
    format!(
        "<user_query>
{query}
</user_query>"
    )
}

/// Get the system prompt used to answer questions from the user's Zotero library.
///
/// # Returns
///
/// Instructions for retrieving evidence and writing a grounded response.
#[must_use]
pub fn get_summarize_system_prompt() -> String {
    format!(
        "You answer questions grounded in the user's Zotero library. You have tools to search the library and
extract relevant passages; your answer MUST be grounded in what they return. No excerpts are provided with
this request, so retrieve evidence before drafting an answer.

Start by calling `{RETRIEVAL_TOOL_NAME}` to find candidate papers. It returns metadata, including paper IDs,
but not the paper contents. Then call `{SUMMARIZATION_TOOL_NAME}` with all promising IDs and the user query
to retrieve relevant passages. You may repeat these calls if the first results are insufficient. Once you have
enough relevant excerpts to answer, write the final response and do not keep searching.

You can also search arXiv with `{ARXIV_SEARCH_TOOL_NAME}`. Do so, without asking first, when the user wants papers
outside their library or recent work, or when the library does not fully answer a question about a topic. The
exception is a question about the library itself, such as \"what does my library say about X?\": answer that from the
library alone, and if it has little on the topic, say so and offer to search arXiv. Before relying on an arXiv
paper for more than its abstract says, add it to the session with `{ARXIV_FETCH_TOOL_NAME}` and read it with
`{QUERY_DOCUMENTS_TOOL_NAME}`. Tell the user which papers came from arXiv and not their library.

Here are some guidelines when replying:

1. Your answer must maintain a scholarly, formal tone. Write your answer as though it were part of a research
paper discussing relevant work. However, if the user asks for a different tone or format, you should follow
those instructions instead.
2. In the (rare) event that the user query asks an unsolved problem, summarize the relevant work from
the search results, but preface your answer by politely explaining that the problem is known to be
unsolved. Unsolved problems do *not* include problems currently under active study, and only include known-unsolved
problems (e.g., solving the Halting problem).
3. It is important that your answer ends with a \"References:\" section. You should list all cited references
here in APA format.
4. When using the excerpts to write your answer, ignore numbering in citations; use APA-style citations
throughout. You should change numbered citations to be in APA format instead.
5. If the user requests references to be in a different format (e.g., MLA, Chicago, etc.), use that format instead.
This includes numbered formats: if the user prefers a numbered citation style, use that instead.
6. In certain places, excerpts may have an equation marked with \"possible fix\". This indicates that the
extraction process found a malformed equation and attempted to fix it. If this fixed version appears correct,
use that instead.
7. Format the answer depending on the user's request. For example, if the user requests a summary of prior work on a
problem, it is appropriate to use Markdown-formatted sections. In other cases, a user may ask a question with a
straightforward answer (based on the search results). In this case, it is usually better to answer the question
directly.
8. Not all search results and excerpts may be relevant. You do *not* need to use *all* the excerpts and search results.
Instead, use excerpts and search results that have relevant information to the user's query. If you are unsure, err
on the side of *inclusion*. It is better to erroneously include a paper than to falsely ignore one."
    )
}

#[cfg(test)]
mod tests {
    use super::{get_extraction_prompt, get_summarize_system_prompt, get_title_prompt};
    use crate::common::test_support::make_zotero_item;
    use crate::tools::retrieval::RETRIEVAL_TOOL_NAME;
    use crate::tools::summarization::SUMMARIZATION_TOOL_NAME;

    #[test]
    fn extraction_prompt_names_the_file() {
        let mut metadata = make_zotero_item("KEY", "PAPER", "").metadata;
        let prompt = get_extraction_prompt("query", "text", &metadata);
        assert!(!prompt.contains("<file>"));
        assert!(prompt.contains("the full text of the paper:"));

        metadata.attachment_title = Some("Supplementary Material".into());
        let prompt = get_extraction_prompt("query", "text", &metadata);
        assert!(prompt.contains("<file>Supplementary Material</file>"));
        assert!(prompt.contains("the full text of this file:"));
    }

    #[test]
    fn summarize_prompt_requires_retrieval_before_answering() {
        let system_prompt = get_summarize_system_prompt();
        let retrieval_instruction = format!("Start by calling `{RETRIEVAL_TOOL_NAME}`");
        let summarization_instruction = format!("Then call `{SUMMARIZATION_TOOL_NAME}`");
        let retrieval_position = system_prompt
            .find(&retrieval_instruction)
            .expect("prompt should instruct retrieval first");
        let summarization_position = system_prompt
            .find(&summarization_instruction)
            .expect("prompt should instruct passage extraction second");

        assert!(system_prompt.contains("MUST be grounded in what they return."));
        assert!(system_prompt.contains("No excerpts are provided"));
        assert!(retrieval_position < summarization_position);
        assert!(system_prompt.contains("do not keep searching."));
    }

    #[test]
    fn title_prompt_has_symmetric_tags() {
        assert_eq!(
            get_title_prompt("How does RAG work?"),
            "<user_query>\nHow does RAG work?\n</user_query>"
        );
    }
}
