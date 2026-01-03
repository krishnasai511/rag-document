import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { fetchVectorData } from "./prepare";
import readline from "node:readline/promises";

const llm = new ChatGoogleGenerativeAI({
  model: "gemini-2.5-flash-lite",
  temperature: 0,
});

export async function chat() {
  // convert the query to vector first

  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
  });

  while (true) {
    const question = await rl.question("you:");

    if (question == "/bye") {
      break;
    }

    const docsContent = await fetchVectorData(question);

    const formatedQuery = [
      {
        role: "system",
        content: `you are smart ai assistant who answers question asked about company from context i provide.
        Context start
        ---------------
         ${docsContent}
         ----------------
         Context ends.
         Any question that is related to company information, always needs to be found from context.
         `,
      },
      {
        role: "user",
        content: question,
      },
    ];

    const assisMessage = await llm.invoke(formatedQuery);

    console.log("Assistant::", assisMessage.content);
  }
  rl.close();
}

// chat({ query: "How many number of pto's we have in my company?" });
// chat({
//   query:
//     "How many number of pto's we have in my company for contract employees?",
// });
// chat({ query: "Is company taking out us for vacation?" });
// chat({ query: "Is the vacation information available in the doc i provide?" });

// chat({ query: "Does company takes us out on vacation?" });
// chat({ query: "what is the weather in irving, tx?" });
chat();
